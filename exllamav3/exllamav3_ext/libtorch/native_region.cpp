#include "native_region.h"
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>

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
            inputs[i].value.numel()==inputs[i].value.size(-1),
            "Native region: prefix binding must be a single contiguous row");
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
        bool prefix=std::find(prefix_inputs.begin(),prefix_inputs.end(),i)!=prefix_inputs.end();
        bool layout=prefix ? (t.dim()==(int64_t)b.shape.size() && t.is_contiguous() &&
            t.numel()==t.size(-1) && t.numel()>0 && t.numel()<=b.value.numel()) :
            (t.sizes()==at::IntArrayRef(b.shape) && t.strides()==at::IntArrayRef(b.strides));
        TORCH_CHECK(t.defined() && t.device()==b.device && t.scalar_type()==b.dtype &&
            layout,
            "Native region: incompatible input");
    }
}
void NativeCapturedRegion::launch(const std::vector<at::Tensor>& values) {
    for (size_t i=0;i<values.size();++i) if (values[i].data_ptr()!=inputs[i].pointer)
        AT_CUDA_CHECK(cudaMemcpyAsync(inputs[i].pointer,values[i].data_ptr(),
            values[i].nbytes(),cudaMemcpyDeviceToDevice,stream));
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
