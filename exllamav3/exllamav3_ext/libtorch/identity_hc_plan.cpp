#include "identity_hc_plan.h"
#include "mlp.h"
#include "../hc_mix.cuh"
#include "../norm.cuh"
#include <ATen/Functions.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>

BC_IdentityHCPlan::BC_IdentityHCPlan(std::vector<std::vector<at::Tensor>> weights,
    std::vector<std::vector<double>> eps, int64_t b, int64_t q)
    : batch(b),query(q),rows(b*q),hidden(3072),thread(std::this_thread::get_id())
{
    TORCH_CHECK(b>=1 && b<=3 && q>=1 && q<=6 && weights.size()==2 && eps.size()==2,
                "Identity HC: invalid specialization");
    TORCH_CHECK(weights[0].size()==5 && weights[0][0].defined() && weights[0][0].is_cuda(),
                "Identity HC: CUDA weights required");
    device=weights[0][0].device();
    c10::cuda::CUDAGuard guard(device);
    stream=at::cuda::getCurrentCUDAStream().stream();
    shape={b,q,4,hidden};
    for (int i=0;i<2;++i) {
        TORCH_CHECK(weights[i].size()==5 && eps[i].size()==5,"Identity HC: invalid site");
        for (double e:eps[i]) TORCH_CHECK(std::isfinite(static_cast<float>(e)) && e>0 &&
            static_cast<float>(e)>0,"Identity HC: invalid epsilon");
        auto& w=weights[i];
        for (auto& t:w) TORCH_CHECK(t.defined() && t.device()==device && t.is_contiguous(),
                                    "Identity HC: invalid weight layout/placement");
        TORCH_CHECK(w[0].sizes()==at::IntArrayRef({8,4*hidden}) && w[0].scalar_type()==at::kHalf &&
                    w[1].sizes()==at::IntArrayRef({8}) && w[1].scalar_type()==at::kFloat &&
                    w[2].sizes()==at::IntArrayRef({2}) && w[2].scalar_type()==at::kFloat,
                    "Identity HC: invalid gate weights");
        for (int j=3;j<5;++j) TORCH_CHECK(w[j].sizes()==at::IntArrayRef({hidden}) &&
            (w[j].scalar_type()==at::kHalf || w[j].scalar_type()==at::kBFloat16),
            "Identity HC: invalid norm weight");
        auto& s=sites[i];s.weights=std::move(w);s.eps=std::move(eps[i]);
        auto opts=s.weights[0].options().dtype(at::kFloat);
        s.partials=at::empty({rows,hc_mix_num_chunks(rows,4*hidden),9},opts);
        s.post=at::empty({rows,4},opts);
        s.collapsed=at::empty({rows,hidden},opts);
        s.normalized=at::empty({rows,hidden},opts.dtype(at::kHalf));
        s.output=s.normalized.view({b,q,hidden});
        for (const auto& t:s.weights) bind(t);
        for (const auto& t:{s.partials,s.post,s.collapsed,s.normalized,s.output}) bind(t);
    }
    post_output=at::empty({rows,hidden},sites[0].collapsed.options());bind(post_output);
    for (auto& g:graphs) g=std::make_unique<Graph>();
}

BC_IdentityHCPlan::~BC_IdentityHCPlan() {
    c10::cuda::CUDAGuard guard(device);
    if (submitted) cudaStreamSynchronize(stream);
    for (auto& g:graphs) g.reset();
}

void BC_IdentityHCPlan::bind(const at::Tensor& t) {
    bindings.push_back({t,t.storage(),t.data_ptr(),t.sizes().vec(),t.strides().vec(),t.scalar_type(),t.device()});
}

void BC_IdentityHCPlan::validate(const at::Tensor& x,const at::Tensor& y,int stage) {
    TORCH_CHECK(x.defined() && x.device()==device && x.scalar_type()==at::kFloat &&
                x.is_contiguous() && x.sizes()==at::IntArrayRef(shape),"Identity HC: invalid residual");
    TORCH_CHECK(std::this_thread::get_id()==thread && at::cuda::getCurrentCUDAStream(device.index()).stream()==stream,
                "Identity HC: invalid execution thread/stream");
    TORCH_CHECK(stage==phase,"Identity HC: invalid stage order");
    if (stage) {
        TORCH_CHECK(active_pointer==x.data_ptr(),"Identity HC: changed live residual");
        TORCH_CHECK(y.defined() && y.device()==device && y.scalar_type()==at::kFloat &&
                    y.is_contiguous() && y.sizes()==at::IntArrayRef({batch,query,hidden}),
                    "Identity HC: invalid boundary");
    }
    for (const auto& b:bindings) TORCH_CHECK(b.tensor.device()==b.device &&
        b.tensor.scalar_type()==b.dtype && b.tensor.sizes()==at::IntArrayRef(b.sizes) &&
        b.tensor.strides()==at::IntArrayRef(b.strides) && b.tensor.data_ptr()==b.pointer,
        "Identity HC: changed fixed binding");
    cudaStreamCaptureStatus status;
    AT_CUDA_CHECK(cudaStreamIsCapturing(stream,&status));
    TORCH_CHECK(status==cudaStreamCaptureStatusNone,"Identity HC: nested capture unsupported");
}

void BC_IdentityHCPlan::run(int stage,const at::Tensor& residual,const at::Tensor& y,Graph* g) {
    if (stage) {
        auto& prev=sites[stage-1];
        rms_norm_input_gr(y,prev.weights[4],post_output,prev.eps[4],g);
        hc_identity_apply_gr(residual,post_output,prev.post,g);
    }
    if (stage<2) {
        auto& s=sites[stage];auto& w=s.weights;auto& e=s.eps;
        hc_identity_mix_gr(residual,w[0],w[1],w[2],e[0],e[1],e[2],s.partials,s.post,s.collapsed,g);
        rms_norm_gr(s.collapsed,w[3],s.normalized,e[3],0.0f,1.0f,g);
    }
}

at::Tensor BC_IdentityHCPlan::execute(int stage,const at::Tensor& x,const at::Tensor& y) {
    validate(x,y,stage);
    c10::cuda::CUDAGuard guard(device);
    auto residual=x.view({rows,4,hidden});
    auto boundary=stage ? y.view({rows,hidden}) : at::Tensor();
    auto& g=*graphs[stage];
    submitted=true;
    if (!graphs_enabled || g.disabled) run(stage,residual,boundary,nullptr);
    else {
        if (!g.ready) {
            GraphCapture capture(g);run(stage,residual,boundary,&g);capture.finish();
            ++graph_captures;
        }
        std::vector<PPTR> args;
        if (stage) {
            args.emplace_back(GP_hc_boundary,boundary.data_ptr());
            args.emplace_back(GP_hc_streams,residual.data_ptr());
            args.emplace_back(GP_hc_boundary,post_output.data_ptr());
        }
        if (stage<2) {
            args.emplace_back(GP_hc_streams,residual.data_ptr());
            args.emplace_back(GP_hc_streams,residual.data_ptr());
        }
        g.launch(args,stream);++graph_replays;
    }
    if (stage==0) {active=x;active_pointer=x.data_ptr();}
    phase=(stage+1)%3;
    if (stage==2) {active=at::Tensor();active_pointer=nullptr;}
    return stage<2 ? sites[stage].output : at::Tensor();
}
at::Tensor BC_IdentityHCPlan::begin(const at::Tensor& x) {return execute(0,x,{});}
at::Tensor BC_IdentityHCPlan::middle(const at::Tensor& x,const at::Tensor& y) {return execute(1,x,y);}
void BC_IdentityHCPlan::finish(const at::Tensor& x,const at::Tensor& y) {execute(2,x,y);}
void BC_IdentityHCPlan::set_graphs(bool enabled) {
    TORCH_CHECK(phase==0,"Identity HC: cannot change execution mode mid-block");graphs_enabled=enabled;
}

void native_mlp_eager(std::shared_ptr<BC_GatedMLP> mlp,at::Tensor x,at::Tensor out) {
    TORCH_CHECK(mlp && x.defined() && out.defined() && x.is_cuda() && x.dim()==3 &&
        x.size(0)==1 && x.size(1)>=1 && x.size(1)<=MAX_BSZN && x.is_contiguous() &&
        x.scalar_type()==at::kHalf && out.device()==x.device() && out.is_contiguous() &&
        out.dim()==3 && out.size(0)==1 && out.size(1)==x.size(1) &&
        (out.scalar_type()==at::kHalf || out.scalar_type()==at::kFloat),
        "Native MLP: invalid input/output");
    TORCH_CHECK(mlp->down && mlp->guh.device()==x.device() && mlp->guh.dim()==3 &&
        mlp->down->svh.device()==x.device() && x.size(2)==mlp->guh.size(2) &&
        out.size(2)==mlp->down->svh.numel(),"Native MLP: incompatible operands");
    c10::cuda::CUDAGuard guard(x.device());
    mlp->run_bszN_gr(x,out,x.size(1),nullptr);
}
