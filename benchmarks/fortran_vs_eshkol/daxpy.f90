! DAXPY + Dot-Product Fortran 2008 baseline (ADR-0066 Phase 3)
program daxpy_bench
  use, intrinsic :: iso_fortran_env, only: dp => real64, int64
  implicit none
  integer, parameter :: N = 1000000
  integer, parameter :: ITERS = 50
  real(dp), allocatable :: x(:), y(:)
  real(dp) :: a, checksum
  integer :: i, it
  integer(int64) :: t0, t1, rate

  allocate(x(N), y(N))
  a = 2.5_dp
  do i = 1, N
    x(i) = real(mod(i, 97), dp) * 0.01_dp
    y(i) = real(mod(i, 89), dp) * 0.02_dp
  end do

  call system_clock(t0, rate)
  do it = 1, ITERS
    y = a * x + y
  end do
  checksum = sum(y)
  call system_clock(t1)

  write(*, '(A,F12.4,A,F14.4)') 'fortran_ms=', real(t1 - t0, dp) * 1000.0_dp / real(rate, dp), &
       ' checksum=', checksum
  deallocate(x, y)
end program daxpy_bench
