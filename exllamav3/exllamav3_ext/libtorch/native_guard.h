#pragma once
#include "../graph.cuh"
#include <thread>
#include "native_region.h"

// A compiled fingerprint of qualified Python module bindings. Owners are weak
// so a plan stored on a module cannot keep that module alive through a cycle.
// Constants/references and tensor metadata are checked every invocation; only
// resolving the policy and allocating its records are amortized.
struct NativeModuleGuard {
    struct Attribute {
        py::str name;py::object expected;bool identity,missing,empty,sequence;
        std::vector<py::object> elements;
    };
    struct Owner {py::weakref reference;py::object type;std::vector<Attribute> attrs;};
    struct TensorBinding {
        at::Tensor value;c10::Storage allocation;void* pointer;std::vector<int64_t> sizes,strides;
        at::ScalarType dtype;at::Device device;
    };
    std::vector<Owner> owners;
    std::vector<TensorBinding> tensors;
    std::vector<py::str> absent, false_keys, norm_keys;
    std::vector<std::pair<py::str,py::object>> required_params;
    std::vector<std::shared_ptr<NativeResourceLease>> resources;
    std::vector<int64_t> shape, strides;
    at::ScalarType dtype;
    at::Device device;
    std::thread::id thread;
    cudaStream_t stream;
    NativeModuleGuard(std::vector<std::tuple<py::object,std::string,bool>> attributes,
        std::vector<at::Tensor> weights,const at::Tensor& x,
        std::vector<std::string> absent,std::vector<std::string> false_keys,
        std::vector<std::string> norm_keys);
    bool check(const at::Tensor& x,const py::dict& params);
    void require_parameter(std::string key,py::object value);
    void require_resource(std::shared_ptr<NativeResourceLease> resource) {
        TORCH_CHECK(resource && resource->alive(),"Native guard: closed resource");
        resources.push_back(std::move(resource));
    }
};
