#include "jaxpip.h"

#include <onnxruntime/onnxruntime_cxx_api.h>

#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static Ort::Env* ort_env = nullptr;
static Ort::Session* ort_session = nullptr;
static Ort::MemoryInfo* memory_info = nullptr;

static std::string input_name;
static std::string output_energy_name;
static std::string output_forces_name;
static std::string loaded_model_path;

static int last_error_code = JAXPIP_OK;
static std::string last_error_message;

static void clear_last_error()
{
    last_error_code = JAXPIP_OK;
    last_error_message.clear();
}

static int set_last_error(int code, const std::string& msg)
{
    last_error_code = code;
    last_error_message = msg;
    std::cerr << msg << std::endl;
    return code;
}

static void release_ort_resources()
{
    if (ort_session) {
        delete ort_session;
        ort_session = nullptr;
    }
    if (memory_info) {
        delete memory_info;
        memory_info = nullptr;
    }
    if (ort_env) {
        delete ort_env;
        ort_env = nullptr;
    }
    input_name.clear();
    output_energy_name.clear();
    output_forces_name.clear();
    loaded_model_path.clear();
}

extern "C" {

int init_jaxpip_model_status(const char* model_path)
{
    if (model_path == nullptr || model_path[0] == '\0') {
        return set_last_error(
            JAXPIP_ERR_INVALID_ARG,
            "ONNX Runtime initialization error: model_path must be a non-empty string.");
    }

    if (ort_session != nullptr) {
        if (loaded_model_path == model_path) {
            clear_last_error();
            return JAXPIP_OK;
        }
        return set_last_error(
            JAXPIP_ERR_ALREADY_INITIALIZED,
            "ONNX Runtime initialization error: model already initialized with '" + loaded_model_path +
                "'; call finalize_jaxpip_model() before loading '" + std::string(model_path) + "'.");
    }

    try {
        ort_env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "JaxPIP_ORT");
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        ort_session = new Ort::Session(*ort_env, model_path, session_options);
        if (ort_session->GetInputCount() < 1 || ort_session->GetOutputCount() < 2) {
            release_ort_resources();
            return set_last_error(
                JAXPIP_ERR_INIT_FAILED,
                "ONNX Runtime initialization error: model must have at least 1 input and 2 outputs (energy, forces).");
        }
        memory_info = new Ort::MemoryInfo(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault));

        Ort::AllocatorWithDefaultOptions allocator;
        input_name = ort_session->GetInputNameAllocated(0, allocator).get();
        output_energy_name = ort_session->GetOutputNameAllocated(0, allocator).get();
        output_forces_name = ort_session->GetOutputNameAllocated(1, allocator).get();
        loaded_model_path = model_path;

        clear_last_error();
        std::cout << "JaxPIP ONNX model loaded successfully (backend: ONNX Runtime)." << std::endl;
        return JAXPIP_OK;
    } catch (const std::exception& e) {
        release_ort_resources();
        return set_last_error(
            JAXPIP_ERR_INIT_FAILED,
            std::string("ONNX Runtime initialization error: ") + e.what());
    } catch (...) {
        release_ort_resources();
        return set_last_error(
            JAXPIP_ERR_INIT_FAILED,
            "ONNX Runtime initialization error: unknown exception.");
    }
}

void init_jaxpip_model(const char* model_path)
{
    (void)init_jaxpip_model_status(model_path);
}

int eval_jaxpip_model_status(const double* coords, const int* num_atoms, double* energy, double* forces)
{
    if (!ort_session || !memory_info) {
        return set_last_error(
            JAXPIP_ERR_NOT_INITIALIZED,
            "Error: Model not initialized! Call init_jaxpip_model first.");
    }

    if (coords == nullptr || num_atoms == nullptr || energy == nullptr || forces == nullptr || *num_atoms <= 0) {
        return set_last_error(
            JAXPIP_ERR_INVALID_ARG,
            "ONNX Runtime evaluation error: invalid arguments (null pointer or num_atoms <= 0).");
    }

    try {
        int64_t n_atoms = *num_atoms;
        size_t tensor_size = static_cast<size_t>(n_atoms) * 3;

        std::vector<int64_t> input_shape = { n_atoms, 3 };

        Ort::Value input_tensor = Ort::Value::CreateTensor<double>(
            *memory_info, const_cast<double*>(coords), tensor_size, input_shape.data(), input_shape.size());

        const char* input_names[] = { input_name.c_str() };
        const char* output_names[] = { output_energy_name.c_str(), output_forces_name.c_str() };

        auto output_tensors = ort_session->Run(
            Ort::RunOptions{ nullptr },
            input_names, &input_tensor, 1,
            output_names, 2);

        if (output_tensors.size() != 2 || !output_tensors[0].IsTensor() || !output_tensors[1].IsTensor()) {
            return set_last_error(
                JAXPIP_ERR_EVAL_FAILED,
                "ONNX Runtime evaluation error: expected 2 output tensors (energy, forces).");
        }

        auto e_info = output_tensors[0].GetTensorTypeAndShapeInfo();
        auto f_info = output_tensors[1].GetTensorTypeAndShapeInfo();
        if (e_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE || e_info.GetElementCount() != 1) {
            return set_last_error(
                JAXPIP_ERR_EVAL_FAILED,
                "ONNX Runtime evaluation error: energy output must be a scalar double tensor (size 1).");
        }
        if (f_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE || f_info.GetElementCount() != tensor_size) {
            return set_last_error(
                JAXPIP_ERR_EVAL_FAILED,
                "ONNX Runtime evaluation error: forces output must be a double tensor of size " +
                    std::to_string(tensor_size) + ", got " + std::to_string(f_info.GetElementCount()) + ".");
        }

        const double* out_energy = output_tensors[0].GetTensorData<double>();
        const double* out_forces = output_tensors[1].GetTensorData<double>();
        *energy = out_energy[0];
        std::memcpy(forces, out_forces, tensor_size * sizeof(double));

        clear_last_error();
        return JAXPIP_OK;
    } catch (const std::exception& e) {
        return set_last_error(
            JAXPIP_ERR_EVAL_FAILED,
            std::string("ONNX Runtime evaluation error: ") + e.what());
    } catch (...) {
        return set_last_error(
            JAXPIP_ERR_EVAL_FAILED,
            "ONNX Runtime evaluation error: unknown exception.");
    }
}

void eval_jaxpip_model(const double* coords, const int* num_atoms, double* energy, double* forces)
{
    (void)eval_jaxpip_model_status(coords, num_atoms, energy, forces);
}

int jaxpip_is_initialized(void)
{
    return (ort_session != nullptr && memory_info != nullptr) ? 1 : 0;
}

int jaxpip_last_error_code(void)
{
    return last_error_code;
}

const char* jaxpip_last_error_message(void)
{
    return last_error_message.c_str();
}

void finalize_jaxpip_model(void)
{
    release_ort_resources();
    clear_last_error();
}

} // extern "C"
