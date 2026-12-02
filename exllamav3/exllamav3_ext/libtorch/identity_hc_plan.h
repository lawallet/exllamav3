#pragma once
#include "../graph.cuh"
#include <array>
#include <memory>
#include <thread>

struct BC_GatedMLP;
void native_mlp_eager(std::shared_ptr<BC_GatedMLP> mlp, at::Tensor x, at::Tensor out);

// Exact identity-HC plumbing. External tensors are patched into graph nodes;
// no input staging or intermediate residual publication copies are needed.
struct BC_IdentityHCPlan {
    struct Binding {
        at::Tensor tensor;
        c10::Storage allocation;
        void* pointer;
        std::vector<int64_t> sizes, strides;
        at::ScalarType dtype;
        at::Device device;
    };
    struct Site {
        std::vector<at::Tensor> weights;
        std::vector<double> eps;
        at::Tensor partials, post, collapsed, normalized, output;
    };
    std::array<Site,2> sites;
    std::array<std::unique_ptr<Graph>,3> graphs;
    std::vector<Binding> bindings;
    std::vector<int64_t> shape;
    int64_t batch, query, rows, hidden;
    at::Device device{at::kCPU};
    std::thread::id thread;
    cudaStream_t stream;
    at::Tensor post_output, active;
    void* active_pointer=nullptr;
    int phase=0;
    bool graphs_enabled=true;
    bool submitted=false;
    uint64_t graph_captures=0, graph_replays=0;
    BC_IdentityHCPlan(std::vector<std::vector<at::Tensor>> weights,
        std::vector<std::vector<double>> eps, int64_t batch, int64_t query);
    ~BC_IdentityHCPlan();
    void bind(const at::Tensor& tensor);
    void validate(const at::Tensor& x, const at::Tensor& y, int stage);
    void run(int stage, const at::Tensor& residual, const at::Tensor& boundary, Graph* graph);
    at::Tensor execute(int stage, const at::Tensor& x, const at::Tensor& y);
    at::Tensor begin(const at::Tensor& x);
    at::Tensor middle(const at::Tensor& x, const at::Tensor& y);
    void finish(const at::Tensor& x, const at::Tensor& y);
    void set_graphs(bool enabled);
};
