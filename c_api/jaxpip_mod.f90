module jaxpip_mod
    use iso_c_binding
    implicit none

    integer(kind=c_int), parameter :: JAXPIP_OK = 0_c_int
    integer(kind=c_int), parameter :: JAXPIP_ERR_INVALID_ARG = 1_c_int
    integer(kind=c_int), parameter :: JAXPIP_ERR_NOT_INITIALIZED = 2_c_int
    integer(kind=c_int), parameter :: JAXPIP_ERR_INIT_FAILED = 3_c_int
    integer(kind=c_int), parameter :: JAXPIP_ERR_EVAL_FAILED = 4_c_int
    integer(kind=c_int), parameter :: JAXPIP_ERR_ALREADY_INITIALIZED = 5_c_int

    interface

    integer(kind=c_int) function init_jaxpip_model_status(model_path) bind(c, name="init_jaxpip_model_status")
        use iso_c_binding, only: c_char, c_int
        implicit none
        character(kind=c_char), dimension(*), intent(in) :: model_path
    end function init_jaxpip_model_status

    subroutine init_jaxpip_model(model_path) bind(c, name="init_jaxpip_model")
        use iso_c_binding, only: c_char
        implicit none
        character(kind=c_char), dimension(*), intent(in) :: model_path
    end subroutine init_jaxpip_model

    integer(kind=c_int) function eval_jaxpip_model_status(coords, num_atoms, energy, forces) &
            bind(c, name="eval_jaxpip_model_status")
        use iso_c_binding, only: c_double, c_int
        implicit none
        real(kind=c_double), intent(in)  :: coords(*)
        integer(kind=c_int), intent(in)  :: num_atoms
        real(kind=c_double), intent(out) :: energy
        real(kind=c_double), intent(out) :: forces(*)
    end function eval_jaxpip_model_status

    subroutine eval_jaxpip_model(coords, num_atoms, energy, forces) bind(c, name="eval_jaxpip_model")
        use iso_c_binding, only: c_double, c_int
        implicit none
        real(kind=c_double), intent(in)  :: coords(*)
        integer(kind=c_int), intent(in)  :: num_atoms
        real(kind=c_double), intent(out) :: energy
        real(kind=c_double), intent(out) :: forces(*)
    end subroutine eval_jaxpip_model

    integer(kind=c_int) function jaxpip_is_initialized() bind(c, name="jaxpip_is_initialized")
        use iso_c_binding, only: c_int
        implicit none
    end function jaxpip_is_initialized

    integer(kind=c_int) function jaxpip_last_error_code() bind(c, name="jaxpip_last_error_code")
        use iso_c_binding, only: c_int
        implicit none
    end function jaxpip_last_error_code

    type(c_ptr) function jaxpip_last_error_message() bind(c, name="jaxpip_last_error_message")
        use iso_c_binding, only: c_ptr
        implicit none
    end function jaxpip_last_error_message

    subroutine finalize_jaxpip_model() bind(c, name="finalize_jaxpip_model")
        implicit none
    end subroutine finalize_jaxpip_model

    end interface

end module jaxpip_mod
