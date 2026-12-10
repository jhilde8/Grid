/*************************************************************************************

Grid physics library, www.github.com/paboyle/Grid

Source file: tests/Test_a2a_mode_sum.cc

Copyright (C) 2026

Author: Jonas Hildebrand <jonas.hildebrand@uconn.edu>

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with this program; if not, write to the Free Software Foundation, Inc.,
51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

See the full license in the file "LICENSE" in the top level distribution directory
*************************************************************************************/

/*
  Regression harness for A2AModeSum, in the same shape as
  Test_a2a_meson_field: the loop slices it builds diffed against a CPU
  reference that shares none of its machinery.

    L_p^{ab}(x) = sum_{i,k} V_i^a(x) M_p(th)[i][k] conj(W_k^b(x))

  for x in the operator window t = th + delta, delta in [dmin, dmax].

    refA  Masaaki's A2ANewPixW then A2ANewVxW (tDense = th), lifted from
          Hadrons/Modules/MContraction: W times M^dagger, then closed
          against the V block at th. The same order as A2AModeSum.
    refB  Masaaki's A2ANewVxPi then A2ANewVxW (tDense = -1): V times M,
          then closed against the raw dense W at each site's own time.
    gemm  A2AModeSum::Compute with LoopGemm
    kern  A2AModeSum::Compute with LoopKernel
    brute the defining double sum written out on the host, one site at a
          time with peekLocalSite: rows i are the V low modes and the V
          high block at th, columns k the W fields, M's column for k taken
          at the site's own time t. No packs, GEMMs or lane handling.

  The test passes on gemm and kern against brute. refA and refB are
  printed against brute too; route A is known to disagree with route B
  (2026-12), and brute decides which one is right.

  Route A step 1 is isolated against Masaaki's old A2APixW, which has no
  dense-W logic and so runs on W_exp: W expanded to nLowW + (h*nt + t)*nsc
  + a, high mode (h, t, a) being the dense W(h, a) on timeslice t only.
  Old PixW returns sum_j conj(W_j) M(i, j), the New one its conjugate.
  Printed per W set (diagnostic, not asserted):
    old vs brute         the old module against the defining sum
    old vs New non-dense New PixW on W_exp, ifDenseRight = false
    old vs New dense     New PixW on dense W, ifDenseRight = true (refA)

  The module bodies are copied verbatim (execute() plus the dimension
  logic of setup()); only the Hadrons plumbing is replaced: par() is a
  struct with the same fields, env objects are arguments or locals,
  HADRONS_ERROR is GRID_ASSERT, and the timers and LOG lines are dropped.

  Two meson-field types per hadron time: a pion-like one closed with the
  light W (nLow low modes) and a kaon-like one closed with a strange W
  (nLowS low modes, 0 by default as in the strange loader). Both are dense
  on the V_l row side. Every batch of both types and two hadron times goes
  through one Compute call, so the W grouping (two K) and the chunking
  (maxBatches below the batch count) are both exercised, and the default
  row block (3) splits both the V low modes and the V high block, so the
  accumulation over row blocks is exercised too. The default window
  wraps through t = nt-1 -> 0 for the first hadron time.

  The meson fields are independent random matrices per p, which is all
  A2AModeSum sees of a momentum. Agreement is to rounding, not bitwise.

  What this does NOT cover: MPI_t > 1 and SIMD_t > 1 (Masaaki's modules
  require both to be 1), the closer, and the module-level IO.

  Usage:
    Test_a2a_mode_sum --grid 8.8.8.16 --mpi 2.1.1.1 \
                      --nlow 4 --nlows 0 --nhit 2 --nmom 2 \
                      --dmin 0 --dmax 3 --max-batches 3 --row-block 3
*/

#include <Grid/Grid.h>
#include <Grid/algorithms/blas/A2AModeSum.h>
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>

using namespace Grid;

typedef WilsonImplD                          FImpl;
typedef typename FImpl::FermionField         FermionField;
typedef typename FImpl::SiteSpinor           vobj;
typedef typename vobj::scalar_object         sobj;
typedef typename vobj::vector_type           vector_type;
typedef iSpinColourMatrix<vector_type>       SpinColourMatrix_v;
typedef iSpinColourVector<vector_type>       SpinColourVector_v;

template <typename T>
using A2AMatrix   = Eigen::Matrix<T, -1, -1, Eigen::RowMajor>;
template <typename T>
using A2AMatrixTr = Eigen::Matrix<T, -1, -1, Eigen::ColMajor>;

typedef A2AMatrix<ComplexD>   Matrix;
typedef A2AMatrixTr<ComplexD> BufferMatrix;
typedef hostVector<ComplexD>  Buffer;

static int OptInt(char **begin, char **end, const std::string &opt, int fallback)
{
  if (GridCmdOptionExists(begin, end, opt))
    return std::stoi(GridCmdOptionPayload(begin, end, opt));
  return fallback;
}

// ================================================================
// Masaaki's old A2APixW
//
// The DiskVector is replaced by the single field at th: the module only
// ever reads meson_f[tmes] with tmes = t_mes_base, asserted here. The
// right views are opened before the thread loop instead of inside it.
// ================================================================
struct OldPixWPar
{
  int t_mes_base;
  int delt_max;
  int delt_min;
};

static void OldPixW(std::vector<SpinColourVector_v> &vec,
                    const std::vector<FermionField> &rightW,
                    const Matrix &mesonTh,
                    const OldPixWPar &par)
{
  GridBase *grid = rightW[0].Grid();
  int nt         = grid->_gdimensions[Tp];
  int stepsize = par.delt_max - par.delt_min + 1;
  int v_os  = ( par.t_mes_base + par.delt_min ); //% grid->_ldimensions[orthogdim]; not necessary

  int orthogdim = 3;

  assert( grid->_ldimensions[orthogdim] >= stepsize );

  std::vector<Matrix> meson;

  int tmin_rep = ( v_os  + nt ) % grid->_ldimensions[orthogdim];
  int tmax_rep = tmin_rep + stepsize - 1;
  for( int tl = tmin_rep ; tl <= tmax_rep ; ++tl ) {
    int t = tl % grid->_ldimensions[orthogdim] + grid->_lstart[orthogdim];
    int tmes;
    int t_tmes;
    for ( int t0 = 0 ; t0 < nt ; t0 += grid->_ldimensions[orthogdim] ) {
      tmes = ( t0 + par.t_mes_base ) % nt;
      t_tmes = t - tmes;
      if ( t_tmes >= par.delt_min && t_tmes <= par.delt_max ) break;
    }
    GRID_ASSERT(tmes == par.t_mes_base);
    meson.push_back(mesonTh);
  }

  int N_i = meson[0].rows();
  int N_j = meson[0].cols();
  assert ( N_j == rightW.size() );

  int rd= grid->_rdimensions[orthogdim];//2
  int e1= grid->_slice_nblock[orthogdim];//1
  int e2= grid->_slice_block [orthogdim];//64 must be 4^3
  int stride=grid->_slice_stride[orthogdim];//128
  int MFrvol = grid->_rdimensions[0]
    *          grid->_rdimensions[1]
    *          grid->_rdimensions[2]
    *          grid->_rdimensions[3]
    /          grid->_rdimensions[orthogdim]
    *          stepsize * N_i;
  vec.assign(MFrvol,Zero());
  int volReal = e1 * e2 * stepsize * N_i;
  assert( volReal == MFrvol );
  (void)rd;
  std::vector<LatticeView<vobj>> rhsView;
  for (auto &fld : rightW) rhsView.push_back(fld.View(CpuRead));
  thread_for(i,N_i,{
    for(int it=0;it<stepsize;it++){
      int r = ( tmin_rep + it ) % grid->_ldimensions[orthogdim];
      int so=r*grid->_ostride[orthogdim];
      for(int j=0;j<N_j;++j){
	auto &rhs_w = rhsView[j];
	for(int n=0;n<e1;n++){
	for(int b=0;b<e2;b++){
	  int ss = so+n*stride+b;
	  int sv = b+e2*(n+e1*(it+stepsize*i));
	  auto right = conjugate(rhs_w[ss]);
	  for(int s1=0;s1<Ns;s1++)
	  for(int c1=0;c1<Nc;c1++){
	    vec[sv]()(s1)(c1) += right()(s1)(c1) * meson[it](i,j);
	  }
	}}
      }
    }
  });
  for (auto &vw : rhsView) vw.ViewClose();
}

// ================================================================
// Masaaki's A2ANewPixW
// ================================================================
struct NewPixWPar
{
    int  tmes;
    int  delt_max;
    int  delt_min;
    bool ifDenseRight;
    bool ifDenseMes;
    int  nLow;
    int  size;
    int  siteBlock;
    int  modeBlock;
};

static void NewPixW(std::vector<FermionField> &vec,
                    const std::vector<FermionField> &rightW,
                    const Matrix &meson,
                    const NewPixWPar &par)
{
    GRID_ASSERT(!(par.nLow < 0 || par.size <= 0 || par.siteBlock <= 0 || par.modeBlock <= 0));
    GRID_ASSERT(!(par.ifDenseRight && par.ifDenseMes));
    GRID_ASSERT(!rightW.empty());
    GridBase *grid = rightW[0].Grid();
    GRID_ASSERT(!(grid->_ndimension != 4 || grid->_isCheckerBoarded));
    GRID_ASSERT(!(grid->_processors[Tp] != 1 || grid->_simd_layout[Tp] != 1));
    for (const auto &field: rightW)
    {
        GRID_ASSERT(field.Grid() == grid);
    }

    int nt_ = grid->_gdimensions[Tp];
    const std::int64_t nTime = std::int64_t(par.delt_max)
                              - std::int64_t(par.delt_min) + 1;
    GRID_ASSERT(!(nt_ <= 0 || nTime < 1 || nTime > nt_));
    const std::size_t nLow = par.nLow;
    const std::size_t nsc = std::size_t(Ns)*FImpl::Dimension;
    std::size_t nRight_ = rightW.size();
    GRID_ASSERT(!(nRight_ < nLow));

    // Arithmetic only for dimensions/allocation, never in the GEMM loop.
    const auto checkedProduct = [](std::size_t a, std::size_t b)
    {
        GRID_ASSERT(!(b && a > std::numeric_limits<std::size_t>::max()/b));
        return a*b;
    };
    std::size_t nActive_ = nRight_;
    std::size_t nMesCols_ = nRight_;
    if (par.ifDenseRight)
    {
        GRID_ASSERT((nRight_ - nLow) % nsc == 0);
        const std::size_t high = checkedProduct(nRight_ - nLow, nt_);
        GRID_ASSERT(!(high > std::numeric_limits<std::size_t>::max() - nLow));
        nMesCols_ = nLow + high;
    }
    else if (par.ifDenseMes)
    {
        GRID_ASSERT((nRight_ - nLow) % (std::size_t(nt_)*nsc) == 0);
        nActive_ = nLow + (nRight_ - nLow)/nt_;
        nMesCols_ = nActive_;
    }
    GRID_ASSERT(!(nMesCols_ > std::size_t(std::numeric_limits<Eigen::Index>::max())));

    int nSimd_ = vector_type::Nsimd();
    std::size_t nSpace_ = std::size_t(grid->_slice_nblock[Tp])*grid->_slice_block[Tp];
    GRID_ASSERT(!(nSpace_ == 0 || nSimd_ < 1 ||
                  nSpace_*std::size_t(nt_) != std::size_t(grid->oSites())));
    std::size_t siteBlock_ = std::min<std::size_t>(par.siteBlock, nSpace_);
    std::size_t modeBlock_ = std::min<std::size_t>(par.modeBlock, par.size);
    const std::size_t nBlockSetup = (nSpace_ - 1)/siteBlock_ + 1;
    int nThread_ = int(std::min<std::size_t>(thread_max(), nBlockSetup));
    std::size_t qMax_ = checkedProduct(checkedProduct(siteBlock_, nSimd_), nsc);
    std::size_t rightStride_ = checkedProduct(qMax_, nActive_);
    std::size_t resultStride_ = checkedProduct(qMax_, modeBlock_);
    std::size_t mesStride_ = par.ifDenseRight ? checkedProduct(modeBlock_, nActive_) : 0;
    const std::size_t nr = checkedProduct(nThread_, rightStride_);
    const std::size_t ny = checkedProduct(nThread_, resultStride_);
    const std::size_t nm = checkedProduct(nThread_, mesStride_);
    const std::size_t maxElements = std::min(
        std::numeric_limits<std::size_t>::max()/sizeof(ComplexD),
        std::size_t(std::numeric_limits<Eigen::Index>::max()));
    GRID_ASSERT(!(nr > maxElements || ny > maxElements - nr || nm > maxElements - nr - ny));

    vec = std::vector<FermionField>(par.size, grid);
    Buffer rightBuf(nr);
    Buffer resultBuf(ny);
    Buffer mesBuf(nm);

    const int tmes = int((std::int64_t(par.tmes) % nt_ + nt_) % nt_);
    assert(vec.size() == std::size_t(par.size));
    assert(rightW.size() == nRight_);

    assert(meson.rows() == par.size);
    GRID_ASSERT(!(meson.rows() != par.size || meson.cols() < 0 ||
                  std::size_t(meson.cols()) != nMesCols_));

    // r is the ACTIVE contracted index, including low modes.
    // Low: r=0,...,nLow-1 maps to itself on both sides.
    // Dense high: r=nLow+h*nsc+a, hence h=(r-nLow)/nsc, a=(r-nLow)%nsc.
    // Expanded partner: nLow+(h*nt+t)*nsc+a. Use t=tmes for dense Mes,
    // and t=tx for dense Right. No d()/k() functions are called in site loops.
    std::vector<std::size_t> rightIndex(nActive_), mesIndex(nActive_);
    for (std::size_t r = 0; r < nActive_; ++r)
    {
        rightIndex[r] = r;
        mesIndex[r] = r;
        if (par.ifDenseMes && r >= nLow)
        {
            const std::size_t h = (r - nLow)/nsc;
            const std::size_t a = (r - nLow)%nsc;
            rightIndex[r] = nLow + (h*nt_ + tmes)*nsc + a;
        }
    }

    ComplexD *mesData = nullptr;
    if (mesStride_ > 0)
    {
        mesData = mesBuf.data();
    }
    const std::size_t e2 = grid->_slice_block[Tp];
    const std::size_t stride = grid->_slice_stride[Tp];
    const std::size_t nBlock = (nSpace_ - 1)/siteBlock_ + 1;
    Eigen::initParallel();

    for (auto &field: vec)
    {
        field = Zero();
    }

    // Views contain pointers, not copies of the lattice fields. Open/close
    // outside OpenMP. Only the active right vectors need an open view.
    std::vector<LatticeView<vobj>> rightView, outView;
    rightView.reserve(nActive_);
    outView.reserve(vec.size());
    try
    {
        for (std::size_t r = 0; r < nActive_; ++r)
        {
            rightView.push_back(rightW[rightIndex[r]].View(CpuRead));
        }
        for (auto &field: vec)
        {
            outView.push_back(field.View(CpuWrite));
        }
        for (std::int64_t delta = par.delt_min; delta <= par.delt_max; ++delta)
        {
            const int tx = int(((std::int64_t(tmes) + delta) % nt_ + nt_) % nt_);
            if (par.ifDenseRight)
            {
                for (std::size_t r = nLow; r < nActive_; ++r)
                {
                    const std::size_t h = (r - nLow)/nsc;
                    const std::size_t a = (r - nLow)%nsc;
                    mesIndex[r] = nLow + (h*nt_ + tx)*nsc + a;
                }
            }
            const std::size_t so = std::size_t(tx)*grid->_ostride[Tp];

            // Same spatial site belongs to one worker, including all lanes.
            // The explicit team size cannot exceed the setup workspace count.
            DO_PRAGMA(omp parallel for schedule(static) num_threads(nThread_))
            for (std::uint64_t ib = 0; ib < nBlock; ++ib)
            {
                const std::size_t tid = thread_num();
                const std::size_t site0 = ib*siteBlock_;
                const std::size_t nb = std::min(siteBlock_, nSpace_ - site0);
                const std::size_t nq = nb*nSimd_*nsc;
                Eigen::Map<BufferMatrix> x(rightBuf.data() + tid*rightStride_, qMax_, nActive_);
                Eigen::Map<BufferMatrix> y(resultBuf.data() + tid*resultStride_, qMax_, modeBlock_);

                // Pack each active right vector once per spatial block.
                for (std::size_t r = 0; r < nActive_; ++r)
                for (std::size_t b = 0; b < nb; ++b)
                {
                    const std::size_t sp = site0 + b;
                    const std::size_t ss = so + (sp/e2)*stride + sp%e2;
                    const auto &rv = rightView[r][ss];
                    for (int lane = 0; lane < nSimd_; ++lane)
                    {
                        const sobj s = extractLane(lane, rv);
                        const std::size_t q0 = (b*nSimd_ + lane)*nsc;
                        for (int spin = 0; spin < Ns; ++spin)
                        for (int colour = 0; colour < FImpl::Dimension; ++colour)
                        {
                            x(q0 + spin*FImpl::Dimension + colour, r) = s()(spin)(colour);
                        }
                    }
                }
                for (std::size_t i0 = 0; i0 < vec.size(); i0 += modeBlock_)
                {
                    const std::size_t ni = std::min(modeBlock_, vec.size() - i0);
                    // Conjugate with Grid's conjugate(): Eigen's adjoint() is a
                    // plain transpose for thrust::complex (CUDA/HIP builds).
                    if (par.ifDenseRight)
                    {
                        Eigen::Map<Matrix> coeff(mesData + tid*mesStride_, modeBlock_, nActive_);
                        for (std::size_t i = 0; i < ni; ++i)
                        for (std::size_t r = 0; r < nActive_; ++r)
                        {
                            coeff(i, r) = conjugate(meson(i0 + i, mesIndex[r]));
                        }
                        y.topLeftCorner(nq, ni).noalias() =
                            x.topRows(nq)*coeff.topRows(ni).transpose();
                    }
                    else
                    {
                        y.topLeftCorner(nq, ni).noalias() =
                            x.topRows(nq)*meson.block(i0, 0, ni, nActive_)
                                .unaryExpr([](const ComplexD &z) { return conjugate(z); })
                                .transpose();
                    }

                    // One complete SIMD object is assigned at a time.
                    for (std::size_t i = 0; i < ni; ++i)
                    for (std::size_t b = 0; b < nb; ++b)
                    {
                        const std::size_t sp = site0 + b;
                        const std::size_t ss = so + (sp/e2)*stride + sp%e2;
                        vobj value;
                        for (int lane = 0; lane < nSimd_; ++lane)
                        {
                            sobj s;
                            const std::size_t q0 = (b*nSimd_ + lane)*nsc;
                            for (int spin = 0; spin < Ns; ++spin)
                            for (int colour = 0; colour < FImpl::Dimension; ++colour)
                            {
                                s()(spin)(colour) = y(q0 + spin*FImpl::Dimension + colour, i);
                            }
                            insertLane(lane, value, s);
                        }
                        outView[i0 + i][ss] = value;
                    }
                }
            }
        }
    }
    catch (...)
    {
        for (auto &view: outView)   view.ViewClose();
        for (auto &view: rightView) view.ViewClose();
        throw;
    }
    for (auto &view: outView)   view.ViewClose();
    for (auto &view: rightView) view.ViewClose();
}

// ================================================================
// Masaaki's A2ANewVxPi
// ================================================================
struct NewVxPiPar
{
    int  tmes;
    int  delt_max;
    int  delt_min;
    bool ifDenseLeft;
    bool ifDenseMes;
    int  nLow;
    int  size;
    int  siteBlock;
    int  modeBlock;
};

static void NewVxPi(std::vector<FermionField> &vec,
                    const std::vector<FermionField> &leftV,
                    const Matrix &meson,
                    const NewVxPiPar &par)
{
    GRID_ASSERT(!(par.nLow < 0 || par.size <= 0 || par.siteBlock <= 0 || par.modeBlock <= 0));
    GRID_ASSERT(!(par.ifDenseLeft && par.ifDenseMes));
    GRID_ASSERT(!leftV.empty());
    GridBase *grid = leftV[0].Grid();
    GRID_ASSERT(!(grid->_ndimension != 4 || grid->_isCheckerBoarded));
    GRID_ASSERT(!(grid->_processors[Tp] != 1 || grid->_simd_layout[Tp] != 1));
    for (const auto &field: leftV)
    {
        GRID_ASSERT(field.Grid() == grid);
    }

    int nt_ = grid->_gdimensions[Tp];
    const std::int64_t nTime = std::int64_t(par.delt_max)
                              - std::int64_t(par.delt_min) + 1;
    GRID_ASSERT(!(nt_ <= 0 || nTime < 1 || nTime > nt_));
    const std::size_t nLow = par.nLow;
    const std::size_t nsc = std::size_t(Ns)*FImpl::Dimension;
    std::size_t nLeft_ = leftV.size();
    GRID_ASSERT(!(nLeft_ < nLow));

    // Arithmetic only for dimensions/allocation, never in the GEMM loop.
    const auto checkedProduct = [](std::size_t a, std::size_t b)
    {
        GRID_ASSERT(!(b && a > std::numeric_limits<std::size_t>::max()/b));
        return a*b;
    };
    std::size_t nActive_ = nLeft_;
    std::size_t nMesRows_ = nLeft_;
    if (par.ifDenseLeft)
    {
        GRID_ASSERT((nLeft_ - nLow) % nsc == 0);
        const std::size_t high = checkedProduct(nLeft_ - nLow, nt_);
        GRID_ASSERT(!(high > std::numeric_limits<std::size_t>::max() - nLow));
        nMesRows_ = nLow + high;
    }
    else if (par.ifDenseMes)
    {
        GRID_ASSERT((nLeft_ - nLow) % (std::size_t(nt_)*nsc) == 0);
        nActive_ = nLow + (nLeft_ - nLow)/nt_;
        nMesRows_ = nActive_;
    }
    GRID_ASSERT(!(nMesRows_ > std::size_t(std::numeric_limits<Eigen::Index>::max())));

    int nSimd_ = vector_type::Nsimd();
    std::size_t nSpace_ = std::size_t(grid->_slice_nblock[Tp])*grid->_slice_block[Tp];
    GRID_ASSERT(!(nSpace_ == 0 || nSimd_ < 1 ||
                  nSpace_*std::size_t(nt_) != std::size_t(grid->oSites())));
    std::size_t siteBlock_ = std::min<std::size_t>(par.siteBlock, nSpace_);
    std::size_t modeBlock_ = std::min<std::size_t>(par.modeBlock, par.size);
    const std::size_t nBlockSetup = (nSpace_ - 1)/siteBlock_ + 1;
    int nThread_ = int(std::min<std::size_t>(thread_max(), nBlockSetup));
    std::size_t qMax_ = checkedProduct(checkedProduct(siteBlock_, nSimd_), nsc);
    std::size_t leftStride_ = checkedProduct(qMax_, nActive_);
    std::size_t resultStride_ = checkedProduct(qMax_, modeBlock_);
    std::size_t mesStride_ = par.ifDenseLeft ? checkedProduct(nActive_, modeBlock_) : 0;
    const std::size_t nx = checkedProduct(nThread_, leftStride_);
    const std::size_t ny = checkedProduct(nThread_, resultStride_);
    const std::size_t nm = checkedProduct(nThread_, mesStride_);
    const std::size_t maxElements = std::min(
        std::numeric_limits<std::size_t>::max()/sizeof(ComplexD),
        std::size_t(std::numeric_limits<Eigen::Index>::max()));
    GRID_ASSERT(!(nx > maxElements || ny > maxElements - nx || nm > maxElements - nx - ny));

    vec = std::vector<FermionField>(par.size, grid);
    Buffer leftBuf(nx);
    Buffer resultBuf(ny);
    Buffer mesBuf(nm);

    const int tmes = int((std::int64_t(par.tmes) % nt_ + nt_) % nt_);
    assert(vec.size() == std::size_t(par.size));
    assert(leftV.size() == nLeft_);

    assert(meson.cols() == par.size);
    GRID_ASSERT(!(meson.cols() != par.size || meson.rows() < 0 ||
                  std::size_t(meson.rows()) != nMesRows_));

    // r is the ACTIVE contracted index, including low modes.
    // Low: r=0,...,nLow-1 maps to itself on both sides.
    // Dense high: r=nLow+h*nsc+a, hence h=(r-nLow)/nsc, a=(r-nLow)%nsc.
    // Expanded partner: nLow+(h*nt+t)*nsc+a. Use t=tmes for dense Mes,
    // and t=tx for dense Left. Mapping arithmetic is outside spatial loops.
    const bool denseLeft = par.ifDenseLeft;
    const bool denseMes  = par.ifDenseMes;
    std::vector<std::size_t> leftIndex(nActive_), mesIndex(nActive_);
    for (std::size_t r = 0; r < nActive_; ++r)
    {
        leftIndex[r] = r;
        mesIndex[r]  = r;
    }
    if (denseMes)
    {
        for (std::size_t r = nLow; r < nActive_; ++r)
        {
            const std::size_t h = (r - nLow)/nsc;
            const std::size_t a = (r - nLow)%nsc;
            leftIndex[r] = nLow + (h*nt_ + tmes)*nsc + a;
        }
    }

    ComplexD *mesData = nullptr;
    if (mesStride_ > 0)
    {
        mesData = mesBuf.data();
    }
    const std::size_t e2 = grid->_slice_block[Tp];
    const std::size_t stride = grid->_slice_stride[Tp];
    const std::size_t nBlock = (nSpace_ - 1)/siteBlock_ + 1;
    Eigen::initParallel();

    for (auto &field: vec)
    {
        field = Zero();
    }

    // Views contain pointers, not copies of the lattice fields. Open/close
    // outside OpenMP. Only the active left vectors need an open view.
    std::vector<LatticeView<vobj>> leftView, outView;
    leftView.reserve(nActive_);
    outView.reserve(vec.size());
    try
    {
        for (std::size_t r = 0; r < nActive_; ++r)
        {
            leftView.push_back(leftV[leftIndex[r]].View(CpuRead));
        }
        for (auto &field: vec)
        {
            outView.push_back(field.View(CpuWrite));
        }
        for (std::int64_t delta = par.delt_min; delta <= par.delt_max; ++delta)
        {
            const int tx = int(((std::int64_t(tmes) + delta) % nt_ + nt_) % nt_);
            if (denseLeft)
            {
                for (std::size_t r = nLow; r < nActive_; ++r)
                {
                    const std::size_t h = (r - nLow)/nsc;
                    const std::size_t a = (r - nLow)%nsc;
                    mesIndex[r] = nLow + (h*nt_ + tx)*nsc + a;
                }
            }
            const std::size_t so = std::size_t(tx)*grid->_ostride[Tp];

            // Same spatial site belongs to one worker, including all lanes.
            // The explicit team size cannot exceed the setup workspace count.
            DO_PRAGMA(omp parallel for schedule(static) num_threads(nThread_))
            for (std::uint64_t ib = 0; ib < nBlock; ++ib)
            {
                const std::size_t tid = thread_num();
                const std::size_t site0 = ib*siteBlock_;
                const std::size_t nb = std::min(siteBlock_, nSpace_ - site0);
                const std::size_t nq = nb*nSimd_*nsc;
                Eigen::Map<BufferMatrix> x(leftBuf.data() + tid*leftStride_, qMax_, nActive_);
                Eigen::Map<BufferMatrix> y(resultBuf.data() + tid*resultStride_, qMax_, modeBlock_);

                // Pack each active left vector once per spatial block.
                for (std::size_t r = 0; r < nActive_; ++r)
                for (std::size_t b = 0; b < nb; ++b)
                {
                    const std::size_t sp = site0 + b;
                    const std::size_t ss = so + (sp/e2)*stride + sp%e2;
                    const auto &lv = leftView[r][ss];
                    for (int lane = 0; lane < nSimd_; ++lane)
                    {
                        const sobj s = extractLane(lane, lv);
                        const std::size_t q0 = (b*nSimd_ + lane)*nsc;
                        for (int spin = 0; spin < Ns; ++spin)
                        for (int colour = 0; colour < FImpl::Dimension; ++colour)
                        {
                            x(q0 + spin*FImpl::Dimension + colour, r) = s()(spin)(colour);
                        }
                    }
                }
                for (std::size_t j0 = 0; j0 < vec.size(); j0 += modeBlock_)
                {
                    const std::size_t nj = std::min(modeBlock_, vec.size() - j0);
                    // One branch per GEMM, not per site/spin/colour/mode term.
                    // Keeping this choice here avoids duplicating pack/write loops.
                    if (denseLeft)
                    {
                        Eigen::Map<Matrix> coeff(mesData + tid*mesStride_, nActive_, modeBlock_);
                        for (std::size_t r = 0; r < nActive_; ++r)
                        for (std::size_t j = 0; j < nj; ++j)
                        {
                            coeff(r, j) = meson(mesIndex[r], j0 + j);
                        }
                        y.topLeftCorner(nq, nj).noalias() =
                            x.topRows(nq)*coeff.leftCols(nj);
                    }
                    else
                    {
                        y.topLeftCorner(nq, nj).noalias() =
                            x.topRows(nq)*meson.block(0, j0, nActive_, nj);
                    }

                    // One complete SIMD object is assigned at a time.
                    for (std::size_t j = 0; j < nj; ++j)
                    for (std::size_t b = 0; b < nb; ++b)
                    {
                        const std::size_t sp = site0 + b;
                        const std::size_t ss = so + (sp/e2)*stride + sp%e2;
                        vobj value;
                        for (int lane = 0; lane < nSimd_; ++lane)
                        {
                            sobj s;
                            const std::size_t q0 = (b*nSimd_ + lane)*nsc;
                            for (int spin = 0; spin < Ns; ++spin)
                            for (int colour = 0; colour < FImpl::Dimension; ++colour)
                            {
                                s()(spin)(colour) = y(q0 + spin*FImpl::Dimension + colour, j);
                            }
                            insertLane(lane, value, s);
                        }
                        outView[j0 + j][ss] = value;
                    }
                }
            }
        }
    }
    catch (...)
    {
        for (auto &view: outView)   view.ViewClose();
        for (auto &view: leftView) view.ViewClose();
        throw;
    }
    for (auto &view: outView)   view.ViewClose();
    for (auto &view: leftView) view.ViewClose();
}

// ================================================================
// Masaaki's A2ANewVxW
// ================================================================
struct NewVxWPar
{
    int  tref;
    int  delt_min;
    int  delt_max;
    bool ifDenseLeft;
    bool ifDenseRight;
    int  nLow;
    int  tDense;
};

static void NewVxW(std::vector<SpinColourMatrix_v> &mat,
                   const std::vector<FermionField> &leftV,
                   const std::vector<FermionField> &rightW,
                   const NewVxWPar &par)
{
    GRID_ASSERT(!(par.nLow < 0 || par.tDense < -1));
    assert(!(par.ifDenseLeft && par.ifDenseRight));
    GRID_ASSERT(!(leftV.empty() || rightW.empty()));
    GridBase *grid = leftV[0].Grid();
    GRID_ASSERT(!(grid->_ndimension != 4 || grid->_isCheckerBoarded));
    GRID_ASSERT(!(grid->_processors[Tp] != 1 || grid->_simd_layout[Tp] != 1));
    for (const auto &field: leftV)
    {
        GRID_ASSERT(field.Grid() == grid);
    }
    for (const auto &field: rightW)
    {
        GRID_ASSERT(field.Grid() == grid);
    }

    int nt_ = grid->_gdimensions[Tp];
    const std::int64_t nTime = std::int64_t(par.delt_max)
                              - std::int64_t(par.delt_min) + 1;
    GRID_ASSERT(!(nt_ <= 0 || nTime < 1 || nTime > nt_));
    std::size_t nTime_ = static_cast<std::size_t>(nTime);
    std::size_t nLeft_ = leftV.size();
    std::size_t nRight_ = rightW.size();
    const std::size_t nLowSetup = par.nLow;
    const std::size_t nscSetup = std::size_t(Ns)*FImpl::Dimension;
    GRID_ASSERT(!(nLeft_ < nLowSetup || nRight_ < nLowSetup));
    std::size_t nActive_ = nLeft_;
    if (par.ifDenseLeft || par.ifDenseRight)
    {
        const std::size_t compact = par.ifDenseLeft ? nLeft_ : nRight_;
        const std::size_t expanded = par.ifDenseLeft ? nRight_ : nLeft_;
        const std::size_t high = compact - nLowSetup;
        GRID_ASSERT(high % nscSetup == 0);
        GRID_ASSERT(!(high > (std::numeric_limits<std::size_t>::max() - nLowSetup)/nt_));
        GRID_ASSERT(expanded == nLowSetup + high*std::size_t(nt_));
        nActive_ = compact;
    }
    else
    {
        GRID_ASSERT(nLeft_ == nRight_);
    }

    GRID_ASSERT(!(grid->_slice_nblock[Tp] <= 0 || grid->_slice_block[Tp] <= 0 ||
                  grid->_slice_stride[Tp] <= 0 || grid->_ostride[Tp] <= 0));
    const std::size_t e1 = grid->_slice_nblock[Tp];
    const std::size_t e2Setup = grid->_slice_block[Tp];
    GRID_ASSERT(!(e1 > std::numeric_limits<std::size_t>::max()/e2Setup));
    std::size_t nSpace_ = e1*e2Setup;
    GRID_ASSERT(!(nSpace_ > std::numeric_limits<std::size_t>::max()/std::size_t(nt_) ||
                  nSpace_*std::size_t(nt_) != std::size_t(grid->oSites())));
    std::size_t nOutput_ = nTime_*nSpace_;

    mat = std::vector<SpinColourMatrix_v>(nOutput_, Zero());

    assert(leftV.size() == nLeft_ && rightW.size() == nRight_);
    assert(mat.size() == nOutput_);
    const int tref = int((std::int64_t(par.tref) % nt_ + nt_) % nt_);
    const bool denseLeft = par.ifDenseLeft;
    const bool denseRight = par.ifDenseRight;
    const bool localDenseTime = (denseLeft || denseRight) && par.tDense == -1;
    const int fixedDenseTime = par.tDense >= 0 ? par.tDense % nt_ : 0;
    const std::size_t nLow = par.nLow;
    const std::size_t nsc = std::size_t(Ns)*FImpl::Dimension;
    const std::size_t e2 = grid->_slice_block[Tp];
    const std::size_t stride = grid->_slice_stride[Tp];

    // r includes low modes; in a dense case r=nLow+h*nsc+a above nLow.
    // The expanded partner is nLow+(h*nt+sourceTime)*nsc+a.
    std::vector<std::size_t> leftIndex(nActive_), rightIndex(nActive_);
    for (std::size_t r = 0; r < nActive_; ++r)
    {
        leftIndex[r] = r;
        rightIndex[r] = r;
    }
    std::vector<LatticeView<vobj>> leftView, rightView;
    leftView.reserve(nActive_);
    rightView.reserve(nActive_);

    try
    {
        for (std::size_t u = 0; u < nTime_; ++u)
        {
            const std::int64_t delta = std::int64_t(par.delt_min) + std::int64_t(u);
            const int tx = int(((std::int64_t(tref) + delta) % nt_ + nt_) % nt_);
            // Fixed pairing: map/open once. Local pairing: map/open per time.
            // Branches and integer divisions stay OUTSIDE spatial/mode sums.
            if (u == 0 || localDenseTime)
            {
                const std::size_t sourceTime = localDenseTime ? tx : fixedDenseTime;
                if (denseLeft)
                {
                    for (std::size_t r = nLow; r < nActive_; ++r)
                    {
                        const std::size_t h = (r - nLow)/nsc;
                        const std::size_t a = (r - nLow)%nsc;
                        rightIndex[r] = nLow + (h*nt_ + sourceTime)*nsc + a;
                    }
                }
                else if (denseRight)
                {
                    for (std::size_t r = nLow; r < nActive_; ++r)
                    {
                        const std::size_t h = (r - nLow)/nsc;
                        const std::size_t a = (r - nLow)%nsc;
                        leftIndex[r] = nLow + (h*nt_ + sourceTime)*nsc + a;
                    }
                }
                // Views are pointers to existing fields, not field copies.
                // Store them in active-mode order; the hot loop uses only r.
                for (std::size_t r = 0; r < nActive_; ++r)
                {
                    leftView.push_back(leftV[leftIndex[r]].View(CpuRead));
                    rightView.push_back(rightW[rightIndex[r]].View(CpuRead));
                }
            }
            const std::size_t so = std::size_t(tx)*grid->_ostride[Tp];

            // Each thread owns the whole SIMD matrix at one spatial position.
            // No packing/GEMM, dense branch, or global reduction in this loop.
            thread_for(p, nSpace_, {
                const std::size_t ss = so + (p/e2)*stride + p%e2;
                SpinColourMatrix_v sum = Zero();
                for (std::size_t r = 0; r < nActive_; ++r)
                {
                    sum += outerProduct(leftView[r][ss], rightView[r][ss]);
                }
                mat[u*nSpace_ + p] = sum;
            });

            if (localDenseTime)
            {
                for (auto &view: rightView) view.ViewClose();
                for (auto &view: leftView)  view.ViewClose();
                rightView.clear();
                leftView.clear();
            }
        }
    }
    catch (...)
    {
        for (auto &view: rightView) view.ViewClose();
        for (auto &view: leftView)  view.ViewClose();
        throw;
    }
    for (auto &view: rightView) view.ViewClose();
    for (auto &view: leftView)  view.ViewClose();
}

// ================================================================
// Test driver
// ================================================================
struct WSet
{
  const std::vector<FermionField> *W;
  const std::vector<FermionField> *Wexp;
  int         nLowW;
  int         cols;
  std::string name;
};

struct Diff
{
  double ref   = 0.0;
  double normB = 0.0;
  double refB  = 0.0;
  double gemm  = 0.0;
  double kern  = 0.0;
  double gemmB = 0.0;
  double kernG = 0.0;
  std::vector<double> uRef, uB;
  double cRef  = 0.0;
  double cA    = 0.0;
  double cB    = 0.0;
  double cG    = 0.0;
  double cK    = 0.0;
  double pRef  = 0.0;
  double pDiff = 0.0;
  double pNoConj = 0.0;
  double oBrute  = 0.0;
  double oNewN   = 0.0;
  double oNewD   = 0.0;
};

int main(int argc, char *argv[])
{
  Grid_init(&argc, &argv);

  Coordinate latt_size  = GridDefaultLatt();
  Coordinate mpi_layout = GridDefaultMpi();
  GRID_ASSERT(mpi_layout[Tp] == 1);

  Coordinate simd_layout(Nd, 1);
  int nn = vComplexD::Nsimd();
  for (int d = Nd - 2; d >= 0 && nn > 1; d--) {
    simd_layout[d] = 2;
    nn /= 2;
  }
  GRID_ASSERT(nn == 1);
  GridCartesian grid(latt_size, simd_layout, mpi_layout);

  int nt = latt_size[Tp];

  int nLow       = OptInt(argv, argv + argc, "--nlow",        4);
  int nLowS      = OptInt(argv, argv + argc, "--nlows",       0);
  int nHit       = OptInt(argv, argv + argc, "--nhit",        2);
  int nmom       = OptInt(argv, argv + argc, "--nmom",        2);
  int dmin       = OptInt(argv, argv + argc, "--dmin",        0);
  int dmax       = OptInt(argv, argv + argc, "--dmax",        3);
  int maxBatches = OptInt(argv, argv + argc, "--max-batches", 3);
  int rowBlock   = OptInt(argv, argv + argc, "--row-block",   3);
  int siteBlock  = OptInt(argv, argv + argc, "--site-block",  4);
  int modeBlock  = OptInt(argv, argv + argc, "--mode-block",  8);

  GRID_ASSERT(nLow >= 0 && nLowS >= 0 && nHit > 0 && nmom > 0 && maxBatches > 0);
  GRID_ASSERT(dmax >= dmin && dmax - dmin + 1 <= nt);

  const int nsc   = Ns * Nc;
  const int nI    = nLow + nHit * nsc;
  const int nV    = nLow + nHit * nt * nsc;
  const int nWl   = nLow + nHit * nsc;
  const int nWs   = nLowS + nHit * nsc;
  const int colsL = nLow + nHit * nt * nsc;
  const int colsS = nLowS + nHit * nt * nsc;
  const int nTime = dmax - dmin + 1;

  std::vector<int> thList = {nt - 2, nt / 2};
  const int nTh = (int)thList.size();

  std::cout << GridLogMessage << "A2A mode sum: Masaaki's New modules vs A2AModeSum" << std::endl;
  std::cout << GridLogMessage << "  lattice = " << latt_size << ", mpi = " << mpi_layout
            << ", simd = " << simd_layout << std::endl;
  std::cout << GridLogMessage << "  nLow = " << nLow << ", nLowS = " << nLowS
            << ", nHit = " << nHit << ", nmom = " << nmom << std::endl;
  std::cout << GridLogMessage << "  window = [" << dmin << ", " << dmax << "], th = "
            << thList[0] << ", " << thList[1] << ", maxBatches = " << maxBatches << std::endl;

  GridParallelRNG pRNG(&grid);
  pRNG.SeedFixedIntegers({1, 2, 3, 4});

  std::vector<FermionField> V (nV,  &grid);
  std::vector<FermionField> Wl(nWl, &grid);
  std::vector<FermionField> Ws(nWs, &grid);
  for (auto &f : V)  random(pRNG, f);
  for (auto &f : Wl) random(pRNG, f);
  for (auto &f : Ws) random(pRNG, f);

  LatticeInteger tcoor(&grid);
  LatticeCoordinate(tcoor, Tp);
  FermionField zeroField(&grid);
  zeroField = Zero();
  auto expand = [&](const std::vector<FermionField> &W, int nLowW, int cols) {
    std::vector<FermionField> out(cols, &grid);
    for (int k = 0; k < nLowW; k++) out[k] = W[k];
    for (int h = 0; h < nHit; h++)
    for (int t = 0; t < nt; t++)
    for (int sc = 0; sc < nsc; sc++)
      out[nLowW + (h * nt + t) * nsc + sc] = where(tcoor == Integer(t),W[nLowW + h * nsc + sc], zeroField);
    return out;
  };
  std::vector<FermionField> WlExp = expand(Wl, nLow,  colsL);
  std::vector<FermionField> WsExp = expand(Ws, nLowS, colsS);

  WSet sets[2] = {{&Wl, &WlExp, nLow, colsL, "pi"}, {&Ws, &WsExp, nLowS, colsS, "K"}};

  // Same seed on every rank: the meson fields are replicated.
  std::mt19937 gen(42);
  std::normal_distribution<double> gauss(0.0, 1.0);
  std::vector<std::vector<std::vector<Matrix>>> mes(nTh);
  for (int a = 0; a < nTh; a++) {
    mes[a].resize(2);
    for (int f = 0; f < 2; f++) {
      mes[a][f].resize(nmom);
      for (auto &m : mes[a][f]) {
        m.resize(nI, sets[f].cols);
        for (Eigen::Index r = 0; r < m.rows(); r++)
        for (Eigen::Index c = 0; c < m.cols(); c++)
          m(r, c) = ComplexD(gauss(gen), gauss(gen));
      }
    }
  }

  { accelerator_for(i, 1, 1, { (void)i; }); }

  // ---------------- A2AModeSum ----------------
  typedef A2AModeSum<vobj> ModeSum;
  ModeSum ms;

  const int nBatch = nTh * 2 * nTime;
  A2AModeSumSizes sz;
  sz.nLowV      = nLow;
  sz.nHighV     = nHit * nsc;
  sz.maxRows    = rowBlock;
  sz.maxK       = std::max(nWl, nWs);
  sz.maxNmom    = nmom;
  sz.maxBatches = maxBatches;
  sz.nVHigh     = nTh;
  sz.nW         = 2;
  sz.nMF        = nTh * 2;
  sz.nPi        = nBatch;
  sz.maxMFRows  = nI;
  sz.maxMFCols  = std::max(colsL, colsS);
  ms.Allocate(&grid, sz);

  std::vector<int> lowFields(nLow);
  std::iota(lowFields.begin(), lowFields.end(), 0);
  ms.PackVLow(V, lowFields);

  for (int a = 0; a < nTh; a++) {
    std::vector<int> fields;
    for (int h = 0; h < nHit; h++)
    for (int sc = 0; sc < nsc; sc++)
      fields.push_back(nLow + (h * nt + thList[a]) * nsc + sc);
    ms.PackVHigh(a, V, fields);
  }

  for (int f = 0; f < 2; f++) {
    std::vector<int> fields(sets[f].W->size());
    std::iota(fields.begin(), fields.end(), 0);
    ms.PackW(f, *sets[f].W, fields);
  }

  for (int a = 0; a < nTh; a++)
  for (int f = 0; f < 2; f++) {
    std::vector<const ComplexD *> mats;
    for (auto &m : mes[a][f]) mats.push_back(m.data());
    ms.LoadMesonField(a * 2 + f, mats, nI, sets[f].cols);
  }

  const size_t loopWords = (size_t)ms.nxyz * ms.Nsc * ms.Nsc * nmom;
  deviceVector<ComplexD> loopDev((size_t)nBatch * loopWords);

  std::vector<ModeSum::Batch> batches;
  std::vector<std::vector<int>> batchCols;
  std::vector<int> batchMF;
  for (int a = 0; a < nTh; a++)
  for (int f = 0; f < 2; f++)
  for (int u = 0; u < nTime; u++) {
    int b = (a * 2 + f) * nTime + u;
    int t = ((thList[a] + dmin + u) % nt + nt) % nt;
    int nLowW = sets[f].nLowW;
    std::vector<int> cols;
    for (int k = 0; k < nLowW; k++) cols.push_back(k);
    for (int h = 0; h < nHit; h++)
    for (int sc = 0; sc < nsc; sc++)
      cols.push_back(nLowW + (h * nt + t) * nsc + sc);
    batchCols.push_back(cols);
    batchMF.push_back(a * 2 + f);
    batches.push_back({t, a, f, b, loopDev.data() + b * loopWords});
  }

  // Every row block: cut each batch's stack to the block's meson-field
  // rows (low rows first, the high block after nLow), then add it in.
  auto build = [&](A2AModeSumStep2 step2, std::array<double, 2> *timings) {
    std::vector<ModeSum::RowBlock> blocks = ms.RowBlocks(rowBlock);
    for (size_t ib = 0; ib < blocks.size(); ib++) {
      const ModeSum::RowBlock &rb = blocks[ib];
      std::vector<int> rows(rb.n);
      for (int r = 0; r < rb.n; r++) rows[r] = (rb.high ? nLow : 0) + rb.i0 + r;
      for (int b = 0; b < nBatch; b++) ms.CutMesonField(b, batchMF[b], rows, batchCols[b]);
      ms.Compute(nmom, rb, batches, ib > 0, step2, timings);
    }
  };

  std::vector<ComplexD> loopGemm((size_t)nBatch * loopWords);
  std::vector<ComplexD> loopKern((size_t)nBatch * loopWords);

  build(A2AModeSumStep2::LoopGemm, nullptr);
  build(A2AModeSumStep2::LoopKernel, nullptr);

  std::array<double, 2> tGemm = {}, tKern = {};
  build(A2AModeSumStep2::LoopGemm, &tGemm);
  acceleratorCopyFromDevice(loopDev.data(), loopGemm.data(), loopGemm.size() * sizeof(ComplexD));
  build(A2AModeSumStep2::LoopKernel, &tKern);
  acceleratorCopyFromDevice(loopDev.data(), loopKern.data(), loopKern.size() * sizeof(ComplexD));

  std::cout << GridLogMessage << "[gemm] step 1 " << tGemm[0] * 1e-3 << " ms, step 2 "
            << tGemm[1] * 1e-3 << " ms" << std::endl;
  std::cout << GridLogMessage << "[kern] step 1 " << tKern[0] * 1e-3 << " ms, step 2 "
            << tKern[1] * 1e-3 << " ms" << std::endl;

  // ---------------- site map: Masaaki (p, lane) -> our spatial index ----------------
  const int nSimd = vector_type::Nsimd();
  const size_t nSpace = (size_t)grid._slice_nblock[Tp] * grid._slice_block[Tp];
  const size_t e2 = grid._slice_block[Tp];
  const size_t stride = grid._slice_stride[Tp];
  Coordinate rdim  = grid._rdimensions;
  Coordinate ldims = grid.LocalDimensions();
  std::vector<int> xOf(nSpace * nSimd);
  for (size_t p = 0; p < nSpace; p++) {
    size_t ss = (p / e2) * stride + p % e2;
    Coordinate ocoor(Nd);
    Lexicographic::CoorFromIndex(ocoor, ss, rdim);
    for (int lane = 0; lane < nSimd; lane++) {
      Coordinate icoor(Nd), lcoor(Nd);
      Lexicographic::CoorFromIndex(icoor, lane, simd_layout);
      for (int d = 0; d < Nd; d++) lcoor[d] = rdim[d] * icoor[d] + ocoor[d];
      lcoor[Tp] = 0;
      int64_t x;
      Lexicographic::IndexFromCoor(lcoor, x, ldims);
      xOf[p * nSimd + lane] = (int)x;
    }
  }
  std::vector<int> plOf(nSpace * nSimd);
  for (size_t pl = 0; pl < nSpace * nSimd; pl++) plOf[xOf[pl]] = (int)pl;

  std::vector<LatticeView<vobj>> vView, wView[2];
  for (auto &fld : V) vView.push_back(fld.View(CpuRead));
  for (int f = 0; f < 2; f++)
    for (auto &fld : *sets[f].W) wView[f].push_back(fld.View(CpuRead));

  // ---------------- reference loops and comparison ----------------
  Diff diff[2];
  for (auto &d : diff) {
    d.uRef.assign(nTime, 0.0);
    d.uB.assign(nTime, 0.0);
  }
  double tRefA = 0.0, tRefB = 0.0;
  for (int a = 0; a < nTh; a++)
  for (int f = 0; f < 2; f++)
  for (int pm = 0; pm < nmom; pm++) {
    const WSet &ws = sets[f];
    const Matrix &M = mes[a][f][pm];
    std::vector<SpinColourMatrix_v> matA, matB;
    double t0;

    std::vector<FermionField> outA;
    t0 = usecond();
    NewPixW(outA, *ws.W, M, {thList[a], dmax, dmin, true, false, ws.nLowW, nI, siteBlock, modeBlock});
    NewVxW(matA, V, outA, {thList[a], dmin, dmax, false, true, nLow, thList[a]});
    tRefA += usecond() - t0;
    std::vector<LatticeView<vobj>> oView;
    for (auto &fld : outA) oView.push_back(fld.View(CpuRead));

    std::vector<SpinColourVector_v> outOld;
    OldPixW(outOld, *ws.Wexp, M, {thList[a], dmax, dmin});
    std::vector<FermionField> outN;
    NewPixW(outN, *ws.Wexp, M, {thList[a], dmax, dmin, false, false, ws.nLowW, nI, siteBlock, modeBlock});
    std::vector<LatticeView<vobj>> nView;
    for (auto &fld : outN) nView.push_back(fld.View(CpuRead));

    t0 = usecond();
    {
      std::vector<FermionField> out;
      NewVxPi(out, V, M, {thList[a], dmax, dmin, false, true, nLow, ws.cols, siteBlock, modeBlock});
      NewVxW(matB, out, *ws.W, {thList[a], dmin, dmax, false, true, ws.nLowW, -1});
    }
    tRefB += usecond() - t0;

    for (int u = 0; u < nTime; u++) {
      size_t b = (size_t)((a * 2 + f) * nTime + u);
      for (size_t p = 0; p < nSpace; p++)
      for (int lane = 0; lane < nSimd; lane++) {
        size_t x = xOf[p * nSimd + lane];
        auto sA = extractLane(lane, matA[u * nSpace + p]);
        auto sB = extractLane(lane, matB[u * nSpace + p]);
        for (int s1 = 0; s1 < Ns; s1++)
        for (int s2 = 0; s2 < Ns; s2++)
        for (int c1 = 0; c1 < Nc; c1++)
        for (int c2 = 0; c2 < Nc; c2++) {
          int ai = s1 * Nc + c1;
          int ci = s2 * Nc + c2;
          size_t idx = b * loopWords + ((x * nsc + ci) * nmom + pm) * nsc + ai;
          ComplexD rA = sA()(s1, s2)(c1, c2);
          ComplexD rB = sB()(s1, s2)(c1, c2);
          diff[f].ref     += norm2(rA);
          diff[f].normB   += norm2(rB);
          diff[f].refB    += norm2(rB - rA);
          diff[f].gemm    += norm2(loopGemm[idx] - rA);
          diff[f].kern    += norm2(loopKern[idx] - rA);
          diff[f].gemmB   += norm2(loopGemm[idx] - rB);
          diff[f].kernG   += norm2(loopKern[idx] - loopGemm[idx]);
          diff[f].uRef[u] += norm2(rA);
          diff[f].uB[u]   += norm2(rB - rA);
        }
      }
    }

    std::vector<int> rowsV;
    for (int i = 0; i < nLow; i++) rowsV.push_back(i);
    for (int h = 0; h < nHit; h++)
    for (int sc = 0; sc < nsc; sc++)
      rowsV.push_back(nLow + (h * nt + thList[a]) * nsc + sc);
    const int K = (int)ws.W->size();

    for (int u = 0; u < nTime; u++) {
      size_t b = (size_t)((a * 2 + f) * nTime + u);
      int    t = ((thList[a] + dmin + u) % nt + nt) % nt;
      std::vector<int> colsM(K);
      for (int k = 0; k < K; k++)
        colsM[k] = (k < ws.nLowW) ? k
                 : ws.nLowW + (((k - ws.nLowW) / nsc) * nt + t) * nsc + (k - ws.nLowW) % nsc;

      for (size_t x = 0; x < plOf.size(); x++) {
        Coordinate lc(Nd);
        Lexicographic::CoorFromIndex(lc, (int64_t)x, ldims);
        lc[Tp] = t;

        std::vector<sobj> vx(nI), wx(K);
        for (int i = 0; i < nI; i++) peekLocalSite(vx[i], vView[rowsV[i]], lc);
        for (int k = 0; k < K; k++)  peekLocalSite(wx[k], wView[f][k], lc);

        int pl = plOf[x], p = pl / nSimd, lane = pl % nSimd;
        ComplexD L[Ns][Nc][Ns][Nc] = {};
        for (int i = 0; i < nI; i++) {
          ComplexD tmp[Ns][Nc] = {};
          for (int k = 0; k < K; k++) {
            ComplexD m = M(i, colsM[k]);
            for (int s2 = 0; s2 < Ns; s2++)
            for (int c2 = 0; c2 < Nc; c2++)
              tmp[s2][c2] += m * conjugate(wx[k]()(s2)(c2));
          }
          sobj po, pn;
          peekLocalSite(po, oView[i], lc);
          peekLocalSite(pn, nView[i], lc);
          auto pOld = extractLane(lane, outOld[p + nSpace * (u + (size_t)nTime * i)]);
          for (int s2 = 0; s2 < Ns; s2++)
          for (int c2 = 0; c2 < Nc; c2++) {
            ComplexD old = pOld()(s2)(c2);
            diff[f].pRef  += norm2(tmp[s2][c2]);
            diff[f].pDiff += norm2(conjugate(ComplexD(po()(s2)(c2))) - tmp[s2][c2]);
            diff[f].pNoConj += norm2(ComplexD(po()(s2)(c2)) - tmp[s2][c2]);
            diff[f].oBrute += norm2(old - tmp[s2][c2]);
            diff[f].oNewN  += norm2(old - conjugate(ComplexD(pn()(s2)(c2))));
            diff[f].oNewD  += norm2(old - conjugate(ComplexD(po()(s2)(c2))));
          }
          for (int s1 = 0; s1 < Ns; s1++)
          for (int c1 = 0; c1 < Nc; c1++)
          for (int s2 = 0; s2 < Ns; s2++)
          for (int c2 = 0; c2 < Nc; c2++)
            L[s1][c1][s2][c2] += vx[i]()(s1)(c1) * tmp[s2][c2];
        }

        auto sA = extractLane(lane, matA[u * nSpace + p]);
        auto sB = extractLane(lane, matB[u * nSpace + p]);
        for (int s1 = 0; s1 < Ns; s1++)
        for (int s2 = 0; s2 < Ns; s2++)
        for (int c1 = 0; c1 < Nc; c1++)
        for (int c2 = 0; c2 < Nc; c2++) {
          int ai = s1 * Nc + c1;
          int ci = s2 * Nc + c2;
          size_t idx = b * loopWords + ((x * nsc + ci) * nmom + pm) * nsc + ai;
          ComplexD rC = L[s1][c1][s2][c2];
          diff[f].cRef += norm2(rC);
          diff[f].cA   += norm2(ComplexD(sA()(s1, s2)(c1, c2)) - rC);
          diff[f].cB   += norm2(ComplexD(sB()(s1, s2)(c1, c2)) - rC);
          diff[f].cG   += norm2(loopGemm[idx] - rC);
          diff[f].cK   += norm2(loopKern[idx] - rC);
        }
      }
    }
    for (auto &vw : oView) vw.ViewClose();
    for (auto &vw : nView) vw.ViewClose();
  }

  for (auto &vw : vView) vw.ViewClose();
  for (int f = 0; f < 2; f++)
    for (auto &vw : wView[f]) vw.ViewClose();

  std::cout << GridLogMessage << "t_refA = " << tRefA * 1e-6 << " s, t_refB = "
            << tRefB * 1e-6 << " s" << std::endl;

  bool pass = true;
  for (int f = 0; f < 2; f++) {
    for (double *v : {&diff[f].ref, &diff[f].normB, &diff[f].refB, &diff[f].gemm,
                      &diff[f].kern, &diff[f].gemmB, &diff[f].kernG,
                      &diff[f].cRef, &diff[f].cA, &diff[f].cB, &diff[f].cG, &diff[f].cK,
                      &diff[f].pRef, &diff[f].pDiff, &diff[f].pNoConj,
                      &diff[f].oBrute, &diff[f].oNewN, &diff[f].oNewD})
      grid.GlobalSum(*v);
    grid.GlobalSumVector(diff[f].uRef.data(), nTime);
    grid.GlobalSumVector(diff[f].uB.data(), nTime);
    double relB  = std::sqrt(diff[f].refB / diff[f].ref);
    double relG  = std::sqrt(diff[f].gemm / diff[f].ref);
    double relK  = std::sqrt(diff[f].kern / diff[f].ref);
    double relGB = std::sqrt(diff[f].gemmB / diff[f].normB);
    double relKG = std::sqrt(diff[f].kernG / diff[f].normB);
    std::cout << GridLogMessage << "[" << sets[f].name << "] norm2 refA = " << diff[f].ref
              << "  norm2 refB = " << diff[f].normB << std::endl;
    std::cout << GridLogMessage << "[" << sets[f].name << "] vs refA:  refB " << relB
              << "  gemm " << relG << "  kern " << relK << std::endl;
    std::cout << GridLogMessage << "[" << sets[f].name << "] vs refB:  gemm " << relGB
              << "  kern-gemm " << relKG << std::endl;
    for (int u = 0; u < nTime; u++)
      std::cout << GridLogMessage << "[" << sets[f].name << "]   u = " << u
                << " (delta " << dmin + u << ")  refB vs refA "
                << std::sqrt(diff[f].uB[u] / diff[f].uRef[u]) << std::endl;
    double cA = std::sqrt(diff[f].cA / diff[f].cRef);
    double cB = std::sqrt(diff[f].cB / diff[f].cRef);
    double cG = std::sqrt(diff[f].cG / diff[f].cRef);
    double cK = std::sqrt(diff[f].cK / diff[f].cRef);
    std::cout << GridLogMessage << "[" << sets[f].name << "] vs brute: refA " << cA
              << "  refB " << cB << "  gemm " << cG << "  kern " << cK << std::endl;
    std::cout << GridLogMessage << "[" << sets[f].name << "] route A step 1: PixW vs brute "
              << "conj(sum_k M W^*) " << std::sqrt(diff[f].pDiff / diff[f].pRef)
              << "  without conj " << std::sqrt(diff[f].pNoConj / diff[f].pRef) << std::endl;
    std::cout << GridLogMessage << "[" << sets[f].name << "] old PixW vs brute "
              << std::sqrt(diff[f].oBrute / diff[f].pRef)
              << "  vs New non-dense " << std::sqrt(diff[f].oNewN / diff[f].pRef)
              << "  vs New dense " << std::sqrt(diff[f].oNewD / diff[f].pRef) << std::endl;
    pass = pass && diff[f].cRef > 0.0 && cG < 1e-10 && cK < 1e-10;
  }
  GRID_ASSERT(pass);

  std::cout << GridLogMessage << "A2A mode sum: A2AModeSum agrees with the brute-force loop." << std::endl;

  ms.Deallocate();
  Grid_finalize();
  return EXIT_SUCCESS;
}
