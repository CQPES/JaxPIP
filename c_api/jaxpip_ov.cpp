#include "jaxpip.h"

#include <openvino/openvino.hpp>

#include <cstring>
#include <iostream>
#include <memory>
#include <string>

static ov::Core* ov_core = nullptr;
static ov::CompiledModel* ov_compiled_model = nullptr;
static ov::InferRequest* ov_infer_request = nullptr;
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

static void release_ov_resources()
{
    if (ov_infer_request) {
        delete ov_infer_request;
        ov_infer_request = nullptr;
    }
    if (ov_compiled_model) {
        delete ov_compiled_model;
        ov_compiled_model = nullptr;
    }
    if (ov_core) {
        delete ov_core;
        ov_core = nullptr;
    }
    loaded_model_path.clear();
}

extern "C" {

int init_jaxpip_model_status(const char* model_path)
{
    if (model_path == nullptr || model_path[0] == '\0') {
        return set_last_error(
            JAXPIP_ERR_INVALID_ARG,
            "OpenVINO initialization error: model_path must be a non-empty string.");
    }

    if (ov_infer_request != nullptr) {
        if (loaded_model_path == model_path) {
            clear_last_error();
            return JAXPIP_OK;
        }
        return set_last_error(
            JAXPIP_ERR_ALREADY_INITIALIZED,
            "OpenVINO initialization error: model already initialized with '" + loaded_model_path +
                "'; call finalize_jaxpip_model() before loading '" + std::string(model_path) + "'.");
    }

    try {
        ov_core = new ov::Core();
        std::shared_ptr<ov::Model> model = ov_core->read_model(model_path);

        ov::AnyMap config = {
            ov::inference_num_threads(1),
            ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY)
        };

        ov_compiled_model = new ov::CompiledModel(ov_core->compile_model(model, "CPU", config));
        if (ov_compiled_model->inputs().size() < 1 || ov_compiled_model->outputs().size() < 2) {
            release_ov_resources();
            return set_last_error(
                JAXPIP_ERR_INIT_FAILED,
                "OpenVINO initialization error: model must have at least 1 input and 2 outputs (energy, forces).");
        }
        ov_infer_request = new ov::InferRequest(ov_compiled_model->create_infer_request());
        loaded_model_path = model_path;

        clear_last_error();
        std::cout << "JaxPIP ONNX model loaded successfully (backend: OpenVINO)." << std::endl;
        return JAXPIP_OK;
    } catch (const std::exception& e) {
        release_ov_resources();
        return set_last_error(
            JAXPIP_ERR_INIT_FAILED,
            std::string("OpenVINO initialization error: ") + e.what());
    } catch (...) {
        release_ov_resources();
        return set_last_error(
            JAXPIP_ERR_INIT_FAILED,
            "OpenVINO initialization error: unknown exception.");
    }
}

void init_jaxpip_model(const char* model_path)
{
    (void)init_jaxpip_model_status(model_path);
}

int eval_jaxpip_model_status(const double* coords, const int* num_atoms, double* energy, double* forces)
{
    if (!ov_infer_request) {
        return set_last_error(
            JAXPIP_ERR_NOT_INITIALIZED,
            "Error: Model not initialized! Call init_jaxpip_model first.");
    }

    if (coords == nullptr || num_atoms == nullptr || energy == nullptr || forces == nullptr || *num_atoms <= 0) {
        return set_last_error(
            JAXPIP_ERR_INVALID_ARG,
            "OpenVINO evaluation error: invalid arguments (null pointer or num_atoms <= 0).");
    }

    try {
        size_t n_atoms = static_cast<size_t>(*num_atoms);
        size_t tensor_size = n_atoms * 3;

        ov::Shape input_shape = { n_atoms, 3 };
        ov::Tensor input_tensor(ov::element::f64, input_shape, const_cast<double*>(coords));

        ov_infer_request->set_input_tensor(0, input_tensor);
        ov_infer_request->infer();

        ov::Tensor energy_tensor = ov_infer_request->get_output_tensor(0);
        ov::Tensor forces_tensor = ov_infer_request->get_output_tensor(1);
        if (energy_tensor.get_element_type() != ov::element::f64 || energy_tensor.get_size() != 1) {
            return set_last_error(
                JAXPIP_ERR_EVAL_FAILED,
                "OpenVINO evaluation error: energy output must be a scalar f64 tensor (size 1).");
        }
        if (forces_tensor.get_element_type() != ov::element::f64 || forces_tensor.get_size() != tensor_size) {
            return set_last_error(
                JAXPIP_ERR_EVAL_FAILED,
                "OpenVINO evaluation error: forces output must be an f64 tensor of size " +
                    std::to_string(tensor_size) + ", got " + std::to_string(forces_tensor.get_size()) + ".");
        }

        const double* out_energy = energy_tensor.data<double>();
        const double* out_forces = forces_tensor.data<double>();
        *energy = out_energy[0];
        std::memcpy(forces, out_forces, tensor_size * sizeof(double));

        clear_last_error();
        return JAXPIP_OK;
    } catch (const std::exception& e) {
        return set_last_error(
            JAXPIP_ERR_EVAL_FAILED,
            std::string("OpenVINO evaluation error: ") + e.what());
    } catch (...) {
        return set_last_error(
            JAXPIP_ERR_EVAL_FAILED,
            "OpenVINO evaluation error: unknown exception.");
    }
}

void eval_jaxpip_model(const double* coords, const int* num_atoms, double* energy, double* forces)
{
    (void)eval_jaxpip_model_status(coords, num_atoms, energy, forces);
}

int jaxpip_is_initialized(void)
{
    return (ov_infer_request != nullptr) ? 1 : 0;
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
    release_ov_resources();
    clear_last_error();
}

} // extern "C"

