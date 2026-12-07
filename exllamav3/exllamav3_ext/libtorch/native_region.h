#pragma once
#include "../graph.cuh"
#include <thread>
#include <memory>
#include <atomic>
#include <mutex>

// An external allocation (for example mapped TP transport storage) can be
// explicitly closed while Python still retains a captured graph. Retention
// alone is insufficient: invalidate before freeing the allocation. Launches
// hold the lease lock through submission; invalidation drains every registered
// stream before returning. No Python callbacks run in the replay path.
struct NativeResourceLease {
    std::atomic<bool> open{true};
    bool drained=false;
    std::mutex mutex;
    std::vector<std::pair<at::Device,cudaStream_t>> streams;
    bool alive() const { return open.load(); }
    void register_stream(at::Device device,cudaStream_t stream);
    void invalidate();
};

// Capture-time Python lowers an exact operator sequence once. The executable
// is cloned/owned here; the private owner keeps Torch's graph memory pool alive.
// No borrowed cudaGraphExec_t and no Python dispatch are used during replay.
struct NativeCapturedRegion {
    struct Binding {
        at::Tensor value; c10::Storage allocation; void* pointer;
        std::vector<int64_t> shape, strides;
        at::ScalarType dtype; at::Device device;
    };
    py::object owner;
    std::vector<py::object> bindings_owners;
    cudaGraphExec_t executable=nullptr;
    std::vector<Binding> inputs, outputs;
    std::vector<int64_t> prefix_inputs;
    std::vector<std::shared_ptr<NativeResourceLease>> resources;
    at::Device device;
    cudaStream_t stream;
    std::thread::id thread;
    uint64_t replays=0;
    NativeCapturedRegion(py::object graph, std::vector<at::Tensor> inputs,
                         std::vector<at::Tensor> outputs, std::vector<int64_t> prefix_inputs={});
    ~NativeCapturedRegion();
    void retain(py::object bindings) { bindings_owners.push_back(std::move(bindings)); }
    void require_resource(std::shared_ptr<NativeResourceLease> resource);
    void validate(const std::vector<at::Tensor>& values);
    void launch(const std::vector<at::Tensor>& values);
    std::vector<at::Tensor> run(const std::vector<at::Tensor>& values);
};

// Two-region block boundary. The residual is private until complete() publishes
// its final value. There is no intermediate residual publication/copy.
struct NativeCapturedBlock {
    std::vector<py::object> bindings_owners;
    std::unique_ptr<NativeCapturedRegion> first, tail;
    at::Tensor residual, normalized, boundary, active;
    void* active_pointer=nullptr;
    bool complete_mlp=true;
    std::vector<int64_t> shape;
    uint64_t graph_captures=2, graph_replays=0;
    NativeCapturedBlock(py::object begin_graph, py::object tail_graph,
                        at::Tensor residual, at::Tensor boundary, at::Tensor normalized);
    at::Tensor begin(const at::Tensor& x);
    void complete(const at::Tensor& x, const at::Tensor& y);
    void retain(py::object bindings) { bindings_owners.push_back(std::move(bindings)); }
    void require_resource(std::shared_ptr<NativeResourceLease> resource) {
        first->require_resource(resource);tail->require_resource(std::move(resource));
    }
    void abort() { active=at::Tensor();active_pointer=nullptr; }
};
