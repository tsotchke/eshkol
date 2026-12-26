! 512x512 DGEMM Fortran 2008 baseline (ADR-0066 Phase 3)
program dgemm_bench
  use, intrinsic :: iso_fortran_env, only: dp => real64, int64
  implicit none
  integer, parameter :: N = 512, ITERS = 5
  real(dp), allocatable :: a(:,:), b(:,:), c(:,:)
  integer :: it
  integer(int64) :: t0, t1, rate

  allocate(a(N, N), b(N, N), c(N, N))
  a = 1.0_dp
  b = 1.0_dp

  call system_clock(t0, rate)
  do it = 1, ITERS
    c = matmul(a, b)
  end do
  call system_clock(t1)

  write(*, '(A,F10.4,A,F14.1)') 'fortran_dgemm_ms=', real(t1 - t0, dp) * 1000.0_dp / real(rate, dp), &
       ' sum=', sum(c)
  deallocate(a, b, c)
end program dgemm_bench
