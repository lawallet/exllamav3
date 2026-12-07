#include "native_guard.h"
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <unordered_map>

NativeModuleGuard::NativeModuleGuard(std::vector<std::tuple<py::object,std::string,bool>> attributes,
    std::vector<at::Tensor> weights,const at::Tensor& x,
    std::vector<std::string> no,std::vector<std::string> falsy,std::vector<std::string> norms)
    : shape(x.sizes().vec()),strides(x.strides().vec()),dtype(x.scalar_type()),device(x.device()),
      thread(std::this_thread::get_id())
{
    TORCH_CHECK(x.is_cuda(),"Native guard: CUDA activation required");
    c10::cuda::CUDAGuard guard(device);stream=at::cuda::getCurrentCUDAStream().stream();
    std::unordered_map<PyObject*,size_t> index;
    for (const auto& [obj,key,identity]:attributes) {
        auto it=index.find(obj.ptr());
        size_t i;
        if (it==index.end()) {
            i=owners.size();index[obj.ptr()]=i;
            owners.push_back({py::weakref(obj),py::reinterpret_borrow<py::object>((PyObject*)Py_TYPE(obj.ptr())),{}});
        } else i=it->second;
        py::str name(key);
        py::object value=py::reinterpret_steal<py::object>(PyObject_GetAttr(obj.ptr(),name.ptr()));
        bool missing=false;
        if (!value) {
            if (!PyErr_ExceptionMatches(PyExc_AttributeError)) throw py::error_already_set();
            PyErr_Clear();value=py::none();missing=true;
        }
        bool empty=!identity && (PyDict_Check(value.ptr()) || PyList_Check(value.ptr())) && PyObject_Length(value.ptr())==0;
        bool sequence=identity && (PyList_CheckExact(value.ptr()) || PyTuple_CheckExact(value.ptr()));
        std::vector<py::object> elements;
        if (sequence) for (Py_ssize_t j=0;j<PySequence_Size(value.ptr());++j) {
            auto item=PyList_CheckExact(value.ptr()) ? PyList_GET_ITEM(value.ptr(),j) : PyTuple_GET_ITEM(value.ptr(),j);
            elements.push_back(py::reinterpret_borrow<py::object>(item));
        }
        owners[i].attrs.push_back({name,value,identity,missing,empty,sequence,std::move(elements)});
    }
    for (auto& t:weights) {
        TORCH_CHECK(t.defined(),"Native guard: undefined binding");
        // TensorImpl can acquire different storage through .data/set_. Keep the
        // original allocation alive independently while still checking the live
        // tensor's metadata before every replay.
        tensors.push_back({t,t.storage(),t.data_ptr(),t.sizes().vec(),t.strides().vec(),t.scalar_type(),t.device()});
    }
    for (const auto& k:no) absent.emplace_back(k);
    for (const auto& k:falsy) false_keys.emplace_back(k);
    for (const auto& k:norms) norm_keys.emplace_back(k);
}

void NativeModuleGuard::require_parameter(std::string key,py::object value) {
    for (const auto& item:required_params)
        TORCH_CHECK(item.first.cast<std::string>()!=key,"Native guard: duplicate required parameter");
    required_params.emplace_back(py::str(key),std::move(value));
}

bool NativeModuleGuard::check(const at::Tensor& x,const py::dict& params) {
    for (const auto& resource:resources) if (!resource->alive()) return false;
    if (x.device()!=device || x.scalar_type()!=dtype || x.sizes()!=at::IntArrayRef(shape) ||
        x.strides()!=at::IntArrayRef(strides) || std::this_thread::get_id()!=thread) return false;
    for (const auto& [key,value]:required_params) {
        auto current=PyDict_GetItemWithError(params.ptr(),key.ptr());
        if (PyErr_Occurred()) throw py::error_already_set();
        if (current!=value.ptr()) return false;
    }
    for (const auto& k:absent) if (params.contains(k)) return false;
    for (const auto& k:false_keys) {
        auto v=PyDict_GetItemWithError(params.ptr(),k.ptr());
        if (v) {int yes=PyObject_IsTrue(v);if (yes<0) throw py::error_already_set();if (yes) return false;}
        else if (PyErr_Occurred()) throw py::error_already_set();
    }
    if (params.contains("export_state_norm_keys")) {
        auto exports=params["export_state_norm_keys"];
        if (!exports.is_none()) for (const auto& k:norm_keys) {
            int found=PySequence_Contains(exports.ptr(),k.ptr());
            if (found<0) throw py::error_already_set();if (found) return false;
        }
    }
    for (const auto& o:owners) {
        py::object obj=o.reference();
        if (obj.is_none() || (PyObject*)Py_TYPE(obj.ptr())!=o.type.ptr()) return false;
        for (const auto& a:o.attrs) {
            py::object value=py::reinterpret_steal<py::object>(PyObject_GetAttr(obj.ptr(),a.name.ptr()));
            if (!value) {
                if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
                    PyErr_Clear();if (a.missing) continue;return false;
                }
                throw py::error_already_set();
            }
            if (a.missing) return false;
            if (a.sequence) {
                // Pin each captured member and detect in-place list edits. An
                // unchanged container pointer alone is not a binding guarantee.
                if (value.ptr()!=a.expected.ptr() || PySequence_Size(value.ptr())!=(Py_ssize_t)a.elements.size()) return false;
                for (size_t j=0;j<a.elements.size();++j) {
                    auto item=PyList_CheckExact(value.ptr()) ? PyList_GET_ITEM(value.ptr(),j) : PyTuple_GET_ITEM(value.ptr(),j);
                    if (item!=a.elements[j].ptr()) return false;
                }
                continue;
            }
            if (a.empty) {
                if (Py_TYPE(value.ptr())!=Py_TYPE(a.expected.ptr()) || PyObject_Length(value.ptr())!=0) return false;
                continue;
            }
            if (value.ptr()==a.expected.ptr()) continue;
            if (a.identity) return false;
            int equal=PyObject_RichCompareBool(value.ptr(),a.expected.ptr(),Py_EQ);
            if (equal<0) throw py::error_already_set();if (!equal) return false;
        }
    }
    for (const auto& b:tensors) if (b.value.device()!=b.device || b.value.scalar_type()!=b.dtype ||
        b.value.sizes()!=at::IntArrayRef(b.sizes) || b.value.strides()!=at::IntArrayRef(b.strides) ||
        b.value.data_ptr()!=b.pointer) return false;
    c10::cuda::CUDAGuard guard(device);
    if (at::cuda::getCurrentCUDAStream().stream()!=stream) return false;
    cudaStreamCaptureStatus status;
    AT_CUDA_CHECK(cudaStreamIsCapturing(stream,&status));
    return status==cudaStreamCaptureStatusNone;
}
