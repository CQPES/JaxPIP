#ifndef JAXPIP_H_
#define JAXPIP_H_

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Thread-safety & lifecycle contract:
 *   This C API maintains process-global backend state (single active model,
 *   single inference request, and last-error buffer) and is NOT thread-safe.
 *   Callers must invoke these functions from a single thread or serialize all
 *   calls externally.  Call finalize_jaxpip_model() before loading a different
 *   model path.
 */

/** Status codes returned by *_status functions and jaxpip_last_error_code(). */
enum {
    JAXPIP_OK = 0,
    JAXPIP_ERR_INVALID_ARG = 1,
    JAXPIP_ERR_NOT_INITIALIZED = 2,
    JAXPIP_ERR_INIT_FAILED = 3,
    JAXPIP_ERR_EVAL_FAILED = 4,
    JAXPIP_ERR_ALREADY_INITIALIZED = 5
};

/**
 * @brief Initialize the inference runtime and load the JaxPIP ONNX model.
 *        Returns JAXPIP_OK (0) on success or a non-zero error code on failure.
 *        Calling again with the exact same path is an idempotent no-op
 *        returning JAXPIP_OK; calling with a different path while a model is
 *        loaded returns JAXPIP_ERR_ALREADY_INITIALIZED without modifying the
 *        active model (call finalize_jaxpip_model() first).
 *        On failure, partial resources are cleaned up and details are stored
 *        for jaxpip_last_error_code() / jaxpip_last_error_message().
 *
 * @param model_path Path to the exported ONNX model file.
 * @return 0 on success, non-zero error code on failure.
 */
int init_jaxpip_model_status(const char* model_path);

/**
 * @brief Legacy void wrapper around init_jaxpip_model_status().
 *        Callers may inspect jaxpip_is_initialized() or jaxpip_last_error_code()
 *        after calling this function to check whether initialization succeeded.
 *
 * @param model_path Path to the exported ONNX model file.
 */
void init_jaxpip_model(const char* model_path);

/**
 * @brief Evaluate the potential energy and analytical forces with status return.
 *        Verifies output tensor types (double / FP64) and element counts
 *        (1 scalar energy and 3 * num_atoms forces) before writing outputs.
 *
 * @param coords    Flattened 1D array of atomic coordinates [x1, y1, z1, ...].
 *                  Size must be 3 * num_atoms.
 * @param num_atoms Pointer to the number of atoms in the system.
 * @param energy    Pointer to store the output potential energy.
 * @param forces    Flattened 1D array to store the output analytical forces.
 *                  Size will be 3 * num_atoms.
 * @return 0 on success, non-zero error code on failure.
 */
int eval_jaxpip_model_status(const double* coords, const int* num_atoms, double* energy, double* forces);

/**
 * @brief Legacy void wrapper around eval_jaxpip_model_status().
 *        Callers may inspect jaxpip_last_error_code() after calling this function.
 */
void eval_jaxpip_model(const double* coords, const int* num_atoms, double* energy, double* forces);

/**
 * @brief Return 1 if a model is currently initialized, 0 otherwise.
 */
int jaxpip_is_initialized(void);

/**
 * @brief Return the status code (JAXPIP_OK == 0) of the most recent API call.
 */
int jaxpip_last_error_code(void);

/**
 * @brief Return the NUL-terminated error message of the most recent failed call,
 *        or an empty string "" if the most recent call succeeded.
 *        The returned pointer remains valid until the next JaxPIP C API call.
 */
const char* jaxpip_last_error_message(void);

/**
 * @brief Clean up and release backend runtime resources.
 *        This function should be called at the end of the simulation.
 */
void finalize_jaxpip_model(void);

#ifdef __cplusplus
}
#endif

#endif // JAXPIP_H_
