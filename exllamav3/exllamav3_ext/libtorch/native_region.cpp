#include "native_region.h"
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <functional>

void NativeResourceLease::register_stream(at::Device device,cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(mutex);
    TORCH_CHECK(alive(),"Native resource: closed");
    auto value=std::make_pair(device,stream);
    if (std::find(streams.begin(),streams.end(),value)==streams.end()) streams.push_back(value);
}

void NativeResourceLease::invalidate() {
    std::lock_guard<std::mutex> lock(mutex);
    open.store(false);
    if (drained) return;
    for (auto [device,stream]:streams) {
        c10::cuda::CUDAGuard guard(device);
        AT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    drained=true;
}

void NativeCapturedRegion::require_resource(std::shared_ptr<NativeResourceLease> resource) {
    TORCH_CHECK(resource,"Native region: missing resource lease");
    resource->register_stream(device,stream);
    if (std::find(resources.begin(),resources.end(),resource)==resources.end()) {
        resources.push_back(std::move(resource));
        // A stable lock order also permits regions sharing several resources.
        std::sort(resources.begin(),resources.end(),[](const auto& a,const auto& b) {
            return std::less<NativeResourceLease*>{}(a.get(),b.get());
        });
    }
}

NativeCapturedRegion::NativeCapturedRegion(py::object graph,
    std::vector<at::Tensor> in, std::vector<at::Tensor> out,std::vector<int64_t> prefixes)
    : owner(std::move(graph)), device(in.empty()?at::Device(at::kCPU):in[0].device()),
      thread(std::this_thread::get_id())
{
    prefix_inputs=std::move(prefixes);
    TORCH_CHECK(!in.empty() && device.is_cuda(), "Native region: CUDA inputs required");
    c10::cuda::CUDAGuard guard(device);
    stream=at::cuda::getCurrentCUDAStream().stream();
    for (auto pair : {std::make_pair(&in,&inputs),std::make_pair(&out,&outputs)})
        for (const auto& t:*pair.first) {
            TORCH_CHECK(t.defined() && t.device()==device && t.is_contiguous(),
                        "Native region: contiguous colocated bindings required");
            pair.second->push_back({t,t.storage(),t.data_ptr(),t.sizes().vec(),t.strides().vec(),t.scalar_type(),t.device()});
        }
    for (auto i:prefix_inputs) {
        TORCH_CHECK(i>=0 && i<(int64_t)inputs.size() && inputs[i].value.dim()>0 &&
            inputs[i].value.numel()>0,
            "Native region: prefix binding must contain contiguous nonempty rows");
    }
    auto source=reinterpret_cast<cudaGraph_t>(owner.attr("raw_cuda_graph")().cast<uintptr_t>());
    TORCH_CHECK(source,"Native region: retained graph required");
    cudaGraph_t clone=nullptr;
    AT_CUDA_CHECK(cudaGraphClone(&clone,source));
    auto error=cudaGraphInstantiate(&executable,clone,nullptr,nullptr,0);
    cudaGraphDestroy(clone);
    AT_CUDA_CHECK(error);
}
NativeCapturedRegion::~NativeCapturedRegion() {
    c10::cuda::CUDAGuard guard(device);
    // The executor launches a cloned graph outside Torch's replay method. Drain
    // its bound stream before releasing the private allocator pool/inputs.
    // This is lifecycle work, never part of ordinary replay.
    if (replays) cudaStreamSynchronize(stream);
    if (executable) cudaGraphExecDestroy(executable);
}
void NativeCapturedRegion::validate(const std::vector<at::Tensor>& values) {
    for (const auto& resource:resources)
        TORCH_CHECK(resource->alive(),"Native region: closed resource");
    TORCH_CHECK(std::this_thread::get_id()==thread &&
        at::cuda::getCurrentCUDAStream(device.index()).stream()==stream,
        "Native region: changed thread/stream");
    cudaStreamCaptureStatus status;
    AT_CUDA_CHECK(cudaStreamIsCapturing(stream,&status));
    TORCH_CHECK(status==cudaStreamCaptureStatusNone,"Native region: nested capture unsupported");
    TORCH_CHECK(values.size()==inputs.size(),"Native region: wrong input count");
    for (const auto* list:{&inputs,&outputs}) for (const auto& b:*list)
        TORCH_CHECK(b.value.device()==b.device && b.value.scalar_type()==b.dtype &&
            b.value.sizes()==at::IntArrayRef(b.shape) && b.value.strides()==at::IntArrayRef(b.strides) &&
            b.value.data_ptr()==b.pointer,"Native region: changed fixed binding");
    for (size_t i=0;i<values.size();++i) {
        const auto& t=values[i];const auto& b=inputs[i];
        TORCH_CHECK(t.defined(),"Native region: incompatible input");
        bool prefix=std::find(prefix_inputs.begin(),prefix_inputs.end(),i)!=prefix_inputs.end();
        bool layout=t.sizes()==at::IntArrayRef(b.shape) && t.strides()==at::IntArrayRef(b.strides);
        if (prefix) {
            layout=t.dim()==(int64_t)b.shape.size() && t.is_contiguous() && t.numel()>0 &&
                t.size(-1)<=b.shape.back();
            if (layout) for (int64_t d=0;d<t.dim()-1;++d) layout &= t.size(d)==b.shape[d];
            // A compact source alias cannot be expanded in place into pitched
            // destination rows. Reject overlaps before copying any input.
            if (layout && t.device()==b.device) {
                auto src=reinterpret_cast<uintptr_t>(t.data_ptr());
                auto dst=reinterpret_cast<uintptr_t>(b.pointer);
                bool overlap=src<dst+b.value.nbytes() && dst<src+t.nbytes();
                layout &= !overlap || (src==dst && t.strides()==at::IntArrayRef(b.strides));
            }
        }
        TORCH_CHECK(t.defined() && t.device()==b.device && t.scalar_type()==b.dtype &&
            layout,
            "Native region: incompatible input");
    }
}
void NativeCapturedRegion::launch(const std::vector<at::Tensor>& values) {
    std::vector<std::unique_lock<std::mutex>> locks;
    for (const auto& resource:resources) {
        locks.emplace_back(resource->mutex);
        TORCH_CHECK(resource->alive(),"Native region: closed resource");
    }
    for (size_t i=0;i<values.size();++i) if (values[i].data_ptr()!=inputs[i].pointer) {
        bool prefix=std::find(prefix_inputs.begin(),prefix_inputs.end(),i)!=prefix_inputs.end();
        if (prefix && values[i].numel()!=values[i].size(-1)) {
            size_t width=values[i].size(-1)*values[i].element_size();
            size_t pitch=inputs[i].shape.back()*values[i].element_size();
            size_t rows=values[i].numel()/values[i].size(-1);
            AT_CUDA_CHECK(cudaMemcpy2DAsync(inputs[i].pointer,pitch,values[i].data_ptr(),width,
                width,rows,cudaMemcpyDeviceToDevice,stream));
        } else {
            AT_CUDA_CHECK(cudaMemcpyAsync(inputs[i].pointer,values[i].data_ptr(),
                values[i].nbytes(),cudaMemcpyDeviceToDevice,stream));
        }
    }
    AT_CUDA_CHECK(cudaGraphLaunch(executable,stream));++replays;
}
std::vector<at::Tensor> NativeCapturedRegion::run(const std::vector<at::Tensor>& values) {
    validate(values);c10::cuda::CUDAGuard guard(device);launch(values);
    std::vector<at::Tensor> result;for (const auto& b:outputs) result.push_back(b.value);return result;
}
NativeCapturedBlock::NativeCapturedBlock(py::object a,py::object b,at::Tensor x,at::Tensor y,at::Tensor n)
    :residual(x),normalized(n),boundary(y),shape(x.sizes().vec())
{
    first=std::make_unique<NativeCapturedRegion>(a,std::vector<at::Tensor>{x},std::vector<at::Tensor>{n});
    tail=std::make_unique<NativeCapturedRegion>(b,std::vector<at::Tensor>{y},std::vector<at::Tensor>{x});
}
at::Tensor NativeCapturedBlock::begin(const at::Tensor& x) {
    TORCH_CHECK(!active.defined(),"Native block: incomplete previous execution");
    first->validate({x});tail->validate({boundary});
    c10::cuda::CUDAGuard guard(first->device);first->launch({x});active=x;active_pointer=x.data_ptr();++graph_replays;
    return normalized;
}
void NativeCapturedBlock::complete(const at::Tensor& x,const at::Tensor& y) {
    TORCH_CHECK(active.defined() && active_pointer==x.data_ptr(),"Native block: invalid live residual");
    first->validate({x});tail->validate({y});
    c10::cuda::CUDAGuard guard(first->device);tail->launch({y});
    AT_CUDA_CHECK(cudaMemcpyAsync(x.data_ptr(),residual.data_ptr(),x.nbytes(),cudaMemcpyDeviceToDevice,first->stream));
    active=at::Tensor();active_pointer=nullptr;++graph_replays;
}
