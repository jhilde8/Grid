/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: Grid/algorithms/blas/A2AModeSum.h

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
/*  END LEGAL */
#pragma once

NAMESPACE_BEGIN(Grid);

/*
  A2AModeSum

  Builds loop slices at the operator point by summing over A2A modes:

    L_p^{ab}(x) = sum_{i,k} V_i^a(x) Pi_p[i][k] conj(W_k^b(x))

  for every spatial site x of one local timeslice t (the operator time),
  a, b spin-colour indices, and p running over a stack of nmom meson fields
  that share the same V and W blocks (momenta, or any other label).

  The mode index i is the V side: nLowV low modes followed by nHighV high
  modes, the high block being the one diluted at the hadron time th. The
  mode index k is the W side: the W low modes followed by the dense W high
  modes, whose restriction to timeslice t is exactly the block at t. So a
  batch is one (t, th) pair, and Pi is the meson field at th with its
  columns cut to the block at t. Nothing is spatially summed and there are
  no communications: every rank builds the loops on its own sites.

  Two steps per batch:

    1. Mid_p[x][c][i] = sum_k Pi_p[i][k] conj(W_k^c(x))       (GEMM, k = K)
    2. L_p^{ac}(x)   += sum_i V_i^a(x) Mid_p[x][c][i]         (per site)

  Row blocking. i is external in step 1 and the reduction of step 2, so
  it is blocked: a row block is a range of the V low modes or of the V
  high block, each Compute call runs one row block, and step 2 adds into
  the loop (accumulate) from the second block on. Pi and Mid hold one row
  block, which bounds the two largest buffers; the V and W packs stay
  whole and a row block is a pointer offset into them, so nothing is
  repacked per block. One low block plus one high block is the plain
  low/high split. The block size maxRows comes from the caller, which
  drives the loop over RowBlocks, as A2AMesonField does for A2ASpatialSum.

  Step 2 comes in two variants kept for timing:

    LoopGemm    batched GEMM over (batch, site), M = Nsc, N = Nsc*nmom,
                K = rows of the block
    LoopKernel  one accelerator_for over the same output, plain sums

  The resident objects, each its own device buffer, are

    VLow_buf          the V low modes, packed once
    VHigh_bufs[v]     the V high block of one hadron time
    W_bufs[w]         one W set (light, strange), conjugated
    MF_bufs[m]        one whole meson-field stack as read from disk
    Pi_bufs[pi]       a stack cut to one (t, th) pair and one row block

  and a batch names the ones it reads by index (vIndex, wIndex, piIndex).

  Memory layout (all C row-major, Nsc = 12 for a SpinColourVector):
    VLow_buf      [nt][nxyz][nLowV][Nsc]            site-major
    VHigh_bufs[v] [nt][nxyz][nHighV][Nsc]           site-major
    W_bufs[w]     [nt][K][nxyz][Nsc]                conjugated
    MF_bufs[m]    [p][rows][cols]                   verbatim from host
    Pi_bufs[pi]   [p][n][K]                         n rows of the block
    Mid_buf       [b][nxyz][Nsc][nmom][n]           step-1 output
    loop          [nxyz][Nsc][nmom][Nsc]            caller's, loop[x][c][p][a]

  These layouts let both steps run through gemmBatched with its fixed
  leading dimensions and no repack between them; see Step1 and LoopGemm
  for the operand mapping. K is per W set (light and strange low mode
  counts differ), so batches are grouped by wIndex, one GEMM each.

  Usage: Allocate once. PackVLow once, PackW once per W set, PackVHigh per
  hadron time, LoadMesonField per hadron time (the whole stack is reused
  for every operator time). Then per chunk of batches and per row block:
  CutMesonField with the block's rows and the batch's columns, then
  Compute, accumulating after the first block. Deallocate undoes Allocate.

  Closer

  Close contracts two loop slices L1, L2 at the same operator time and site
  with a Gamma pair, the four structures of A2AFourQuarkContractionMT:

    sort0  tr(A) tr(B)                  A = L1 G1_mu, B = L2 G2_mu
    sort1  tr(A B)
    sort2  tr_c[ tr_s(A) tr_s(B) ]
    sort3  tr_s[ tr_c(A) tr_c(B) ]

  summed over the components mu of each Gamma pair and over the local
  sites. Every Gamma is a signed permutation in spin, so A is read from L1
  through a column table and never formed. Loop 2 carries either the same
  nmom as loop 1 (paired p with p) or nmom = 1 (broadcast to every p).

  A pair names its operator time t (local), tau = t_op - t_K, a tsep
  index and p0, the slab momentum of its first loop-1 momentum; the
  result accumulates in a device slab kept for the whole job,

    corr_slab     [nt][nTau][nSep][nMomC][nPairs][4]

  with nTau = max tsep + 1 and nMomC the slab momenta (maxNmom unless
  AllocateClose is given more). p0 lets loop-1 fields built from separate
  stacks, such as two-pion products whose rows sit at different times,
  fill one slab. CloseRing then reduces it over the spatial ranks and
  gathers it along t, as A2ASpatialSum::SumRing does, giving
  [nt_global][nTau][nSep][nMomC][nPairs][4] on every rank. t_K is
  t_op - tau, taken mod nt_global by the caller.

  Usage: AllocateClose once (Gamma pairs, tseps; zeroes the slab), Close
  per chunk of loop pairs, CloseRing at the end. ZeroClose clears the slab
  for another trajectory.

  This header also holds A2AMatrixProduct (below), the products of
  meson-field slices that feed two-pion loops.
*/

enum class A2AModeSumStep2 { LoopGemm, LoopKernel };

struct A2AModeSumSizes
{
  int nLowV;      // V low modes
  int nHighV;     // V high modes at one hadron time
  int maxRows;    // largest row block; sizes Pi and Mid
  int maxK;       // largest W set, low + dense high
  int maxNmom;    // meson fields per stack
  int maxBatches; // batches run together; sets the step-1 output size
  int nVHigh;     // V high blocks resident
  int nW;         // W sets resident
  int nMF;        // whole meson-field stacks resident
  int nPi;        // cut meson-field stacks resident
  int maxMFRows;  // largest whole meson field
  int maxMFCols;
};

template<class vobj>
class A2AModeSum
{
public:
  typedef typename vobj::scalar_type   scalar;
  typedef typename vobj::scalar_object sobj;

  // One loop slice: operator timeslice t (local), the resident objects it
  // reads, and the device destination of nxyz*Nsc*Nsc*nmom scalars laid
  // out loop[x][c][p][a].
  struct Batch
  {
    int     t;
    int     vIndex;
    int     wIndex;
    int     piIndex;
    scalar *loop;
  };

  // n rows from i0 of the V low modes, or of the V high block when high.
  // Pi is cut to the same rows.
  struct RowBlock
  {
    bool high;
    int  i0;
    int  n;
  };

  GridBase *grid;
  int nt, nxyz, Nsc;
  A2AModeSumSizes sz;

  // Sizes recorded by the packs: K of each W set and each cut stack, the
  // rows and stack depth of each cut, and the shape of each whole stack.
  std::vector<int> wK, piK, piRows, piNmom;
  std::vector<int> mfRows, mfCols, mfNmom;

  deviceVector<scalar>              VLow_buf;
  std::vector<deviceVector<scalar>> VHigh_bufs;
  std::vector<deviceVector<scalar>> W_bufs;
  std::vector<deviceVector<scalar>> MF_bufs;
  std::vector<deviceVector<scalar>> Pi_bufs;
  deviceVector<scalar>              Mid_buf;

  // Base pointer of each indexed buffer, on device, so the table-building
  // kernels can resolve a batch's indices. The buffers never move after
  // Allocate, so these are written once.
  deviceVector<scalar *> VHigh_base, W_base, Pi_base;

  // gemmBatched pointer tables, named after the buffer they point into.
  // Step 1 has one entry per batch, step 2 (Site) one per (batch, site).
  // gemmBatched takes the batch count from the table size, so each is
  // resized to the call's count.
  deviceVector<scalar *> Pi_ptrs, W_ptrs, Mid_ptrs;
  deviceVector<scalar *> VSite_ptrs, MidSite_ptrs, LoopSite_ptrs;

  deviceVector<Batch> batch_buf;
  deviceVector<int>   cutRows_buf, cutCols_buf;

  GridBase          *map_grid;
  deviceVector<int>  t_map;
  deviceVector<int>  xyz_map;

  // One closer input: two loop slices (layout as Batch::loop) at local
  // operator time t, written to slab entry (t, tau, sep), loop-1 momentum
  // p at slab momentum p0 + p.
  struct ClosePair
  {
    int           t;
    int           tau;
    int           sep;
    int           p0;
    const scalar *loop1;
    const scalar *loop2;
  };

  // Column s of Gamma has one nonzero entry, value[s] (+-1 or +-i), at row
  // row[s], so L G at column (s, c) is L at column (row[s], c) times value[s].
  struct GammaColumns
  {
    int    row[Ns];
    scalar value[Ns];
  };

  // L G of one loop slice at one site and p: L is element (0, 0) and cs the
  // column stride of loop[x][c][p][a]. Element (r, (s, c)) read on demand.
  struct GammaLoop
  {
    const scalar *L;
    size_t        cs;
    GammaColumns  G;
    accelerator_inline scalar operator()(int r, int s, int c) const
    {
      return L[(size_t)(G.row[s] * Nc + c) * cs + r] * G.value[s];
    }
  };

  // ng Gamma components over nPairs pairs; pair ig owns components
  // gOff[ig] .. gOff[ig+1]-1.
  int ng, nPairs, nTau, nSep, nMomC;
  std::vector<int>           tseps;
  deviceVector<GammaColumns> gamma1_buf, gamma2_buf;
  deviceVector<int>          gOff_buf;
  deviceVector<ClosePair>    pair_buf;

  // part_buf [b][x][p][g][4] per-site terms, corr_slab as above, tile_buf
  // the Pt-slot panel of CloseRing.
  deviceVector<scalar> part_buf, corr_slab, tile_buf;

  A2AModeSum() : grid(nullptr), nt(0), nxyz(0), Nsc(0), sz{}, map_grid(nullptr),
                 ng(0), nPairs(0), nTau(0), nSep(0), nMomC(0) {}

  void Deallocate(void)
  {
    grid = nullptr; map_grid = nullptr;
    nt = 0; nxyz = 0; Nsc = 0;
    sz = A2AModeSumSizes{};
    for (auto *v : {&wK, &piK, &piRows, &piNmom, &mfRows, &mfCols, &mfNmom}) v->clear();
    for (auto *v : {&VHigh_bufs, &W_bufs, &MF_bufs, &Pi_bufs}) {
      v->clear(); v->shrink_to_fit();
    }
    for (auto *v : {&VLow_buf, &Mid_buf}) {
      v->resize(0); v->shrink_to_fit();
    }
    for (auto *v : {&VHigh_base, &W_base, &Pi_base, &Pi_ptrs, &W_ptrs, &Mid_ptrs,
                    &VSite_ptrs, &MidSite_ptrs, &LoopSite_ptrs}) {
      v->resize(0); v->shrink_to_fit();
    }
    for (auto *v : {&cutRows_buf, &cutCols_buf, &t_map, &xyz_map}) {
      v->resize(0); v->shrink_to_fit();
    }
    batch_buf.resize(0); batch_buf.shrink_to_fit();

    ng = 0; nPairs = 0; nTau = 0; nSep = 0; nMomC = 0;
    tseps.clear();
    for (auto *v : {&gamma1_buf, &gamma2_buf}) {
      v->resize(0); v->shrink_to_fit();
    }
    for (auto *v : {&part_buf, &corr_slab, &tile_buf}) {
      v->resize(0); v->shrink_to_fit();
    }
    gOff_buf.resize(0); gOff_buf.shrink_to_fit();
    pair_buf.resize(0); pair_buf.shrink_to_fit();
  }

  // Same decode as A2ASpatialSum::BuildSiteMap: for each (outer site, SIMD
  // lane), the local timeslice and the spatial index within it.
  void BuildSiteMap(void)
  {
    int    osites = grid->oSites();
    int    Nsimd  = vobj::Nsimd();
    size_t npt    = (size_t)osites * Nsimd;

    if (map_grid == grid && t_map.size() == npt) return;

    int nd = grid->_ndimension;
    Coordinate rdimensions = grid->_rdimensions;
    Coordinate ldims       = grid->LocalDimensions();
    Coordinate simd        = grid->_simd_layout;

    std::vector<int> t_host(npt), xyz_host(npt);
    thread_for(sf, osites, {
      Coordinate ocoor(nd);
      Lexicographic::CoorFromIndex(ocoor, sf, rdimensions);
      for (int lane = 0; lane < Nsimd; lane++) {
        Coordinate icoor(nd), lcoor(nd);
        Lexicographic::CoorFromIndex(icoor, lane, simd);
        for (int d = 0; d < nd; d++)
          lcoor[d] = rdimensions[d] * icoor[d] + ocoor[d];

        int l_t = lcoor[nd - 1];
        lcoor[nd - 1] = 0;
        int64_t l_xyz;
        Lexicographic::IndexFromCoor(lcoor, l_xyz, ldims);

        t_host[sf * Nsimd + lane]   = l_t;
        xyz_host[sf * Nsimd + lane] = (int)l_xyz;
      }
    });

    t_map.resize(npt);
    xyz_map.resize(npt);
    acceleratorCopyToDevice(&t_host[0],   &t_map[0],   npt * sizeof(int));
    acceleratorCopyToDevice(&xyz_host[0], &xyz_map[0], npt * sizeof(int));
    map_grid = grid;
  }

  static void PutBases(std::vector<deviceVector<scalar>> &bufs, deviceVector<scalar *> &base)
  {
    std::vector<scalar *> h(bufs.size());
    for (size_t n = 0; n < bufs.size(); n++) h[n] = bufs[n].data();
    base.resize(h.size());
    acceleratorCopyToDevice(&h[0], &base[0], h.size() * sizeof(scalar *));
  }

  // Size every buffer once. The step-1 output dominates the device cost,
  // at maxBatches * nxyz * Nsc * maxNmom * maxRows scalars.
  void Allocate(GridBase *_grid, const A2AModeSumSizes &_sz)
  {
    grid = _grid;
    sz   = _sz;
    GRID_ASSERT(sz.nLowV >= 0 && sz.nHighV > 0 && sz.maxRows > 0);
    GRID_ASSERT(sz.maxK > 0 && sz.maxNmom > 0 && sz.maxBatches > 0);
    GRID_ASSERT(sz.nVHigh > 0 && sz.nW > 0 && sz.nMF > 0 && sz.nPi > 0);
    GRID_ASSERT(sz.maxMFRows > 0 && sz.maxMFCols > 0);

    Coordinate ldims = grid->LocalDimensions();
    nt   = ldims[grid->Nd() - 1];
    nxyz = grid->lSites() / nt;
    Nsc  = sizeof(sobj) / sizeof(scalar);

    BuildSiteMap();

    size_t site = (size_t)nt * nxyz * Nsc;
    VLow_buf.resize(site * sz.nLowV);
    VHigh_bufs.resize(sz.nVHigh);
    for (auto &b : VHigh_bufs) b.resize(site * sz.nHighV);
    W_bufs.resize(sz.nW);
    for (auto &b : W_bufs) b.resize(site * sz.maxK);
    MF_bufs.resize(sz.nMF);
    for (auto &b : MF_bufs) b.resize((size_t)sz.maxNmom * sz.maxMFRows * sz.maxMFCols);
    Pi_bufs.resize(sz.nPi);
    for (auto &b : Pi_bufs) b.resize((size_t)sz.maxNmom * sz.maxRows * sz.maxK);
    Mid_buf.resize((size_t)sz.maxBatches * nxyz * Nsc * sz.maxNmom * sz.maxRows);

    PutBases(VHigh_bufs, VHigh_base);
    PutBases(W_bufs,     W_base);
    PutBases(Pi_bufs,    Pi_base);

    wK.assign(sz.nW, 0);
    piK.assign(sz.nPi, 0);
    piRows.assign(sz.nPi, 0);
    piNmom.assign(sz.nPi, 0);
    mfRows.assign(sz.nMF, 0);
    mfCols.assign(sz.nMF, 0);
    mfNmom.assign(sz.nMF, 0);
  }

  // V low modes, vecs[fields[n]] for n < nLowV.
  void PackVLow(const std::vector<Lattice<vobj>> &vecs, const std::vector<int> &fields)
  {
    GRID_ASSERT((int)fields.size() == sz.nLowV);
    if (sz.nLowV == 0) return;
    PackVectors<true, false>(vecs, fields, VLow_buf.data(), sz.nLowV);
  }

  // The V high block of one hadron time, in the order of the Pi rows
  // i >= nLowV (the caller picks the (hit, sc) fields at th).
  void PackVHigh(int vIndex, const std::vector<Lattice<vobj>> &vecs, const std::vector<int> &fields)
  {
    GRID_ASSERT(vIndex >= 0 && vIndex < sz.nVHigh);
    GRID_ASSERT((int)fields.size() == sz.nHighV);
    PackVectors<true, false>(vecs, fields, VHigh_bufs[vIndex].data(), sz.nHighV);
  }

  // One W set, low then dense high, in the order of the Pi columns.
  void PackW(int wIndex, const std::vector<Lattice<vobj>> &vecs, const std::vector<int> &fields)
  {
    GRID_ASSERT(wIndex >= 0 && wIndex < sz.nW);
    int K = (int)fields.size();
    GRID_ASSERT(K > 0 && K <= sz.maxK);
    wK[wIndex] = K;
    PackVectors<false, true>(vecs, fields, W_bufs[wIndex].data(), K);
  }

  // The device memory of stack mfIndex, now holding nmom row-major nRows x
  // nCols matrices ([p][rows][cols]), for a caller that fills it on the
  // device, e.g. as the output of A2AMatrixProduct::Multiply.
  scalar *MesonFieldWindow(int mfIndex, int nmom, int nRows, int nCols)
  {
    GRID_ASSERT(mfIndex >= 0 && mfIndex < sz.nMF);
    GRID_ASSERT(nmom > 0 && nmom <= sz.maxNmom);
    GRID_ASSERT(nRows > 0 && nRows <= sz.maxMFRows && nCols > 0 && nCols <= sz.maxMFCols);
    mfRows[mfIndex] = nRows;
    mfCols[mfIndex] = nCols;
    mfNmom[mfIndex] = nmom;
    return MF_bufs[mfIndex].data();
  }

  // A whole meson-field stack, one contiguous row-major nRows x nCols host
  // matrix per p, copied verbatim. Loaded once per hadron time and cut for
  // every operator time by CutMesonField.
  void LoadMesonField(int mfIndex, const std::vector<const scalar *> &mats, int nRows, int nCols)
  {
    int     nmom  = (int)mats.size();
    scalar *mf    = MesonFieldWindow(mfIndex, nmom, nRows, nCols);
    size_t  words = (size_t)nRows * nCols;
    for (int p = 0; p < nmom; p++)
      acceleratorCopyToDevice((void *)mats[p], mf + p * words, words * sizeof(scalar));
  }

  // The row blocks of at most iBlock rows: the V low modes, then the V
  // high block.
  std::vector<RowBlock> RowBlocks(int iBlock) const
  {
    GRID_ASSERT(iBlock > 0 && iBlock <= sz.maxRows);
    std::vector<RowBlock> blocks;
    for (int i0 = 0; i0 < sz.nLowV; i0 += iBlock)
      blocks.push_back({false, i0, std::min(iBlock, sz.nLowV - i0)});
    for (int i0 = 0; i0 < sz.nHighV; i0 += iBlock)
      blocks.push_back({true, i0, std::min(iBlock, sz.nHighV - i0)});
    return blocks;
  }

  // Cut a whole stack to one (t, th) pair and one row block:
  // Pi_p[r][k] = MF_p[rows[r]][cols[k]], rows the block's meson-field rows
  // in V pack order, cols in W pack order (low, then the high block at t).
  void CutMesonField(int piIndex, int mfIndex, const std::vector<int> &rows, const std::vector<int> &cols)
  {
    GRID_ASSERT(piIndex >= 0 && piIndex < sz.nPi);
    GRID_ASSERT(mfIndex >= 0 && mfIndex < sz.nMF && mfNmom[mfIndex] > 0);
    int n = (int)rows.size();
    int K = (int)cols.size();
    GRID_ASSERT(n > 0 && n <= sz.maxRows);
    GRID_ASSERT(K > 0 && K <= sz.maxK);
    for (int r : rows) GRID_ASSERT(r >= 0 && r < mfRows[mfIndex]);
    for (int c : cols) GRID_ASSERT(c >= 0 && c < mfCols[mfIndex]);
    piK[piIndex]    = K;
    piRows[piIndex] = n;
    piNmom[piIndex] = mfNmom[mfIndex];

    FitTable(cutRows_buf, n);
    FitTable(cutCols_buf, K);
    acceleratorCopyToDevice((void *)&rows[0], &cutRows_buf[0], n * sizeof(int));
    acceleratorCopyToDevice((void *)&cols[0], &cutCols_buf[0], K * sizeof(int));

    const scalar *mf = MF_bufs[mfIndex].data();
    scalar *pi = Pi_bufs[piIndex].data();
    const int *cr = &cutRows_buf[0];
    const int *cc = &cutCols_buf[0];
    int    ln = n, lK = K;
    size_t rowsMF = mfRows[mfIndex], colsMF = mfCols[mfIndex];
    size_t nout = (size_t)mfNmom[mfIndex] * n * K;

    accelerator_for(idx, nout, 1, {
      int    k = idx % lK;
      size_t r = idx / lK;
      int    i = r % ln;
      size_t p = r / ln;
      pi[idx] = mf[(p * rowsMF + cr[i]) * colsMF + cc[k]];
    });
  }

  // Pack vecs[fields[n]] for all local timeslices, extracting every SIMD
  // lane. SiteMajor gives buf[t][xyz][n][sc] (V), otherwise buf[t][n][xyz][sc] (W).
  template<bool SiteMajor, bool DoConj>
  void PackVectors(const std::vector<Lattice<vobj>> &vecs, const std::vector<int> &fields,
                   scalar *buf, int N)
  {
    int osites = grid->oSites();
    int Nsimd  = vobj::Nsimd();
    int lN = N, lNsc = Nsc, lnxyz = nxyz;
    const int *tm = &t_map[0];
    const int *xm = &xyz_map[0];

    for (int n = 0; n < N; n++) {
      GRID_ASSERT(fields[n] >= 0 && fields[n] < (int)vecs.size());
      GRID_ASSERT(vecs[fields[n]].Grid() == grid);
      autoView(src_v, vecs[fields[n]], AcceleratorRead);
      accelerator_for(sf, osites, Nsimd, {
#ifdef GRID_SIMT
        {
          int lane = acceleratorSIMTlane(Nsimd);
#else
          for (int lane = 0; lane < Nsimd; lane++) {
#endif
          int64_t idx = (int64_t)sf * Nsimd + lane;

          sobj data = extractLane(lane, src_v[sf]);
          if constexpr (DoConj) data = conjugate(data);
          scalar *data_s = (scalar *)&data;

          int64_t base;
          if constexpr (SiteMajor)
            base = (((int64_t)tm[idx] * lnxyz + xm[idx]) * lN + n) * lNsc;
          else
            base = (((int64_t)tm[idx] * lN + n) * lnxyz + xm[idx]) * lNsc;
          for (int sc = 0; sc < lNsc; sc++)
            buf[base + sc] = data_s[sc];
        }
      });
    }
  }

  template<class T>
  static void FitTable(deviceVector<T> &tab, size_t n)
  {
    if (tab.size() != n) tab.resize(n);
  }

  // Step 1, BLAS column-major, both operands transposed:
  //   C[m x n] = A^T * B^T,  m = nmom*nRows, n = nxyz*Nsc, k = K
  //   A = Pi of the block, read as C row-major [p][i][K]       (lda = K)
  //   B = conj W at t,     read as C row-major [K][xyz][sc]    (ldb = n)
  //   C written as C row-major [xyz][sc][p][i]                 (ldc = m)
  // so per site the output is an nRows x (Nsc*nmom) column-major block
  // with ld = nRows, which is what LoopGemm reads as its B operand.
  void Step1(int nmom, int K, int nRows, int nb)
  {
    GridBLAS BLAS;
    for (auto *v : {&Pi_ptrs, &W_ptrs, &Mid_ptrs}) FitTable(*v, nb);

    scalar **pi = &Pi_ptrs[0], **w = &W_ptrs[0], **md = &Mid_ptrs[0];
    scalar *const *pib = &Pi_base[0], *const *wb = &W_base[0];
    scalar *mid = Mid_buf.data();
    const Batch *bd = &batch_buf[0];
    size_t tStr = (size_t)K * nxyz * Nsc;
    size_t mStr = (size_t)nxyz * Nsc * sz.maxNmom * sz.maxRows;

    accelerator_for(b, nb, 1, {
      pi[b] = pib[bd[b].piIndex];
      w[b]  = wb[bd[b].wIndex] + bd[b].t * tStr;
      md[b] = mid + b * mStr;
    });

    BLAS.gemmBatched(GridBLAS_OP_T, GridBLAS_OP_T, nmom * nRows, nxyz * Nsc, K,
                     scalar(1.0), Pi_ptrs, W_ptrs, scalar(0.0), Mid_ptrs);
    BLAS.synchronise();
  }

  // Step 2 as batched GEMM over (batch, site), BLAS column-major:
  //   C[Nsc x Nsc*nmom] = A * B,  k = nRows
  //   A = V rows of the block at (t, xyz), C row-major [i][a]  (lda = Nsc)
  //   B = step-1 block,  read as C row-major [c][p][i]        (ldb = nRows)
  //   C = loop at xyz,   written as C row-major [c][p][a]     (ldc = Nsc)
  // beta = 1 adds onto the earlier row blocks.
  void LoopGemm(int nmom, const RowBlock &rb, int nb, bool accumulate)
  {
    GridBLAS BLAS;
    size_t nbx = (size_t)nb * nxyz;
    for (auto *v : {&VSite_ptrs, &MidSite_ptrs, &LoopSite_ptrs}) FitTable(*v, nbx);

    scalar **vs = &VSite_ptrs[0], **ms = &MidSite_ptrs[0], **lp = &LoopSite_ptrs[0];
    scalar *const *vhb = &VHigh_base[0];
    scalar *vlow = VLow_buf.data(), *mid = Mid_buf.data();
    const Batch *bd = &batch_buf[0];
    int  lnxyz = nxyz, lNsc = Nsc, lnmom = nmom, ln = rb.n, li0 = rb.i0;
    int  lW = rb.high ? sz.nHighV : sz.nLowV;
    bool lhigh = rb.high;
    size_t mStr = (size_t)nxyz * Nsc * sz.maxNmom * sz.maxRows;

    accelerator_for(idx, nbx, 1, {
      int    b   = idx / lnxyz;
      int    x   = idx % lnxyz;
      size_t row = (size_t)bd[b].t * lnxyz + x;
      scalar *vb = lhigh ? vhb[bd[b].vIndex] : vlow;
      vs[idx] = vb + (row * lW + li0) * lNsc;
      ms[idx] = mid + b * mStr + (size_t)x * lNsc * lnmom * ln;
      lp[idx] = bd[b].loop + (size_t)x * lNsc * lNsc * lnmom;
    });

    BLAS.gemmBatched(GridBLAS_OP_N, GridBLAS_OP_N, Nsc, Nsc * nmom, rb.n,
                     scalar(1.0), VSite_ptrs, MidSite_ptrs,
                     scalar(accumulate ? 1.0 : 0.0), LoopSite_ptrs);
    BLAS.synchronise();
  }

  // Step 2 as one kernel, one thread per output element (b, x, c, p, a),
  // the spin-colour index a on the SIMT lanes. Same output as LoopGemm up
  // to summation order.
  void LoopKernel(int nmom, const RowBlock &rb, int nb, bool accumulate)
  {
    scalar *const *vhb = &VHigh_base[0];
    scalar *vlow = VLow_buf.data(), *mid = Mid_buf.data();
    const Batch *bd = &batch_buf[0];
    int  lnxyz = nxyz, lNsc = Nsc, lnmom = nmom, ln = rb.n, li0 = rb.i0;
    int  lW = rb.high ? sz.nHighV : sz.nLowV;
    bool lhigh = rb.high, lacc = accumulate;
    size_t mStr = (size_t)nxyz * Nsc * sz.maxNmom * sz.maxRows;
    size_t nout = (size_t)nb * nxyz * Nsc * nmom;

    accelerator_for(idx, nout, lNsc, {
#ifdef GRID_SIMT
      {
        int a = acceleratorSIMTlane(lNsc);
#else
        for (int a = 0; a < lNsc; a++) {
#endif
        size_t r = idx;
        int    p = r % lnmom;  r /= lnmom;
        int    c = r % lNsc;   r /= lNsc;
        int    x = r % lnxyz;  r /= lnxyz;
        int    b = (int)r;
        size_t row = (size_t)bd[b].t * lnxyz + x;
        size_t col = ((size_t)x * lNsc + c) * lnmom + p;

        const scalar *vb = lhigh ? vhb[bd[b].vIndex] : vlow;
        const scalar *V  = vb + (row * lW + li0) * lNsc + a;
        const scalar *M  = mid + b * mStr + col * ln;

        scalar sum = 0.0;
        for (int i = 0; i < ln; i++) sum += V[(size_t)i * lNsc] * M[i];
        scalar *out = bd[b].loop + col * lNsc + a;
        if (lacc) *out += sum;
        else      *out  = sum;
      }
    });
  }

  // One row block of the loop slice of every batch: written when
  // accumulate is false, added on otherwise. Batches are grouped by wIndex
  // (one K per GEMM) and run maxBatches at a time; each chunk's batch list
  // is copied to the device once and every pointer table is built from it.
  // Every cut stack named must hold nmom meson fields cut to the block's
  // rows and its W set's K.
  //
  // timings[0] accumulates step 1, timings[1] step 2 (tables included).
  void Compute(int nmom, const RowBlock &rb, const std::vector<Batch> &batches,
               bool accumulate,
               A2AModeSumStep2 step2 = A2AModeSumStep2::LoopGemm,
               std::array<double, 2> *timings = nullptr)
  {
    GRID_ASSERT(grid != nullptr);
    GRID_ASSERT(nmom > 0 && nmom <= sz.maxNmom);
    GRID_ASSERT(rb.n > 0 && rb.n <= sz.maxRows && rb.i0 >= 0);
    GRID_ASSERT(rb.i0 + rb.n <= (rb.high ? sz.nHighV : sz.nLowV));
    for (const auto &b : batches) {
      GRID_ASSERT(b.t >= 0 && b.t < nt);
      GRID_ASSERT(b.vIndex >= 0 && b.vIndex < sz.nVHigh);
      GRID_ASSERT(b.wIndex >= 0 && b.wIndex < sz.nW);
      GRID_ASSERT(b.piIndex >= 0 && b.piIndex < sz.nPi);
      GRID_ASSERT(piK[b.piIndex] == wK[b.wIndex] && piNmom[b.piIndex] == nmom);
      GRID_ASSERT(piRows[b.piIndex] == rb.n);
      GRID_ASSERT(b.loop != nullptr);
    }

    for (int w = 0; w < sz.nW; w++) {
      std::vector<Batch> group;
      for (const auto &b : batches)
        if (b.wIndex == w) group.push_back(b);

      for (size_t s = 0; s < group.size(); s += sz.maxBatches) {
        int nb = (int)std::min(group.size() - s, (size_t)sz.maxBatches);
        FitTable(batch_buf, nb);
        acceleratorCopyToDevice(&group[s], &batch_buf[0], nb * sizeof(Batch));
        double dt;

        dt = -usecond();
        Step1(nmom, wK[w], rb.n, nb);
        dt += usecond();
        if (timings) (*timings)[0] += dt;

        dt = -usecond();
        if (step2 == A2AModeSumStep2::LoopGemm) LoopGemm(nmom, rb, nb, accumulate);
        else                                    LoopKernel(nmom, rb, nb, accumulate);
        dt += usecond();
        if (timings) (*timings)[1] += dt;
      }
    }
  }

  static GammaColumns ColumnsOf(Gamma::Algebra alg)
  {
    SpinMatrixD one = Zero();
    for (int s = 0; s < Ns; s++) one()(s, s)() = 1.0;
    SpinMatrixD m = one * Gamma(alg);

    GammaColumns gc;
    for (int s = 0; s < Ns; s++) {
      int nz = 0;
      for (int r = 0; r < Ns; r++) {
        ComplexD v = m()(r, s)();
        if (v.real() != 0.0 || v.imag() != 0.0) {
          gc.row[s]   = r;
          gc.value[s] = scalar(v);
          nz++;
        }
      }
      GRID_ASSERT(nz == 1);
    }
    return gc;
  }

  uint64_t SlabWords(void) const
  {
    return (uint64_t)nt * nTau * nSep * nMomC * nPairs * 4;
  }

  void ZeroClose(void)
  {
    uint64_t words = SlabWords();
    scalar  *slab  = corr_slab.data();
    accelerator_for(i, words, 1, { slab[i] = scalar(0.0); });
  }

  // Gamma pairs gammas1[ig] x gammas2[ig], each a list of components summed
  // with the same mu on both sides (one entry for Identity, four for
  // GammaMU), the tsep list and the slab momenta (0 for maxNmom). Sizes the
  // closer buffers, zeroes the slab.
  void AllocateClose(const std::vector<std::vector<Gamma::Algebra>> &gammas1,
                     const std::vector<std::vector<Gamma::Algebra>> &gammas2,
                     const std::vector<int> &_tseps, int _nMomC = 0)
  {
    GRID_ASSERT(grid != nullptr);
    GRID_ASSERT(_nMomC >= 0);
    GRID_ASSERT(Nsc == Ns * Nc);
    GRID_ASSERT(!gammas1.empty() && gammas1.size() == gammas2.size());
    GRID_ASSERT(!_tseps.empty());
    for (int ts : _tseps) GRID_ASSERT(ts >= 0);

    std::vector<GammaColumns> h1, h2;
    std::vector<int> off(1, 0);
    for (size_t ig = 0; ig < gammas1.size(); ig++) {
      GRID_ASSERT(!gammas1[ig].empty() && gammas1[ig].size() == gammas2[ig].size());
      for (size_t mu = 0; mu < gammas1[ig].size(); mu++) {
        h1.push_back(ColumnsOf(gammas1[ig][mu]));
        h2.push_back(ColumnsOf(gammas2[ig][mu]));
      }
      off.push_back((int)h1.size());
    }
    ng     = (int)h1.size();
    nPairs = (int)gammas1.size();
    tseps  = _tseps;
    nSep   = (int)tseps.size();
    nTau   = 1 + *std::max_element(tseps.begin(), tseps.end());
    nMomC  = (_nMomC > 0) ? _nMomC : sz.maxNmom;

    gamma1_buf.resize(ng);
    gamma2_buf.resize(ng);
    gOff_buf.resize(nPairs + 1);
    acceleratorCopyToDevice(&h1[0],  &gamma1_buf[0], ng * sizeof(GammaColumns));
    acceleratorCopyToDevice(&h2[0],  &gamma2_buf[0], ng * sizeof(GammaColumns));
    acceleratorCopyToDevice(&off[0], &gOff_buf[0],   (nPairs + 1) * sizeof(int));

    part_buf.resize((size_t)sz.maxBatches * nxyz * sz.maxNmom * ng * 4);
    corr_slab.resize(SlabWords());
    ZeroClose();
  }

  // The four structures of A2AFourQuarkContractionMT on A = L1 G1, B = L2 G2.
  // 2Tr cdiag: tr(A) tr(B)
  static accelerator_inline scalar TraceTrace(const GammaLoop &A, const GammaLoop &B)
  {
    scalar trA = 0.0, trB = 0.0;
    for (int s = 0; s < Ns; s++)
    for (int c = 0; c < Nc; c++) {
      trA += A(s * Nc + c, s, c);
      trB += B(s * Nc + c, s, c);
    }
    return trA * trB;
  }

  // 1Tr cdiag: tr(A B) over spin and colour
  static accelerator_inline scalar TraceProduct(const GammaLoop &A, const GammaLoop &B)
  {
    scalar v = 0.0;
    for (int s1 = 0; s1 < Ns; s1++)
    for (int c1 = 0; c1 < Nc; c1++)
    for (int s2 = 0; s2 < Ns; s2++)
    for (int c2 = 0; c2 < Nc; c2++)
      v += A(s1 * Nc + c1, s2, c2) * B(s2 * Nc + c2, s1, c1);
    return v;
  }

  // 2Tr cmix: tr_c[ tr_s(A) tr_s(B) ]
  static accelerator_inline scalar SpinTraceMix(const GammaLoop &A, const GammaLoop &B)
  {
    scalar cm[Nc][Nc];
    for (int c1 = 0; c1 < Nc; c1++)
    for (int c2 = 0; c2 < Nc; c2++) {
      cm[c1][c2] = 0.0;
      for (int s = 0; s < Ns; s++) cm[c1][c2] += A(s * Nc + c1, s, c2);
    }
    scalar v = 0.0;
    for (int c1 = 0; c1 < Nc; c1++)
    for (int c2 = 0; c2 < Nc; c2++) {
      scalar cb = 0.0;
      for (int s = 0; s < Ns; s++) cb += B(s * Nc + c2, s, c1);
      v += cm[c1][c2] * cb;
    }
    return v;
  }

  // 1Tr cmix: tr_s[ tr_c(A) tr_c(B) ]
  static accelerator_inline scalar ColourTraceMix(const GammaLoop &A, const GammaLoop &B)
  {
    scalar sm[Ns][Ns];
    for (int s1 = 0; s1 < Ns; s1++)
    for (int s2 = 0; s2 < Ns; s2++) {
      sm[s1][s2] = 0.0;
      for (int c = 0; c < Nc; c++) sm[s1][s2] += A(s1 * Nc + c, s2, c);
    }
    scalar v = 0.0;
    for (int s1 = 0; s1 < Ns; s1++)
    for (int s2 = 0; s2 < Ns; s2++) {
      scalar sb = 0.0;
      for (int c = 0; c < Nc; c++) sb += B(s2 * Nc + c, s1, c);
      v += sm[s1][s2] * sb;
    }
    return v;
  }

  // Per-site terms, one thread per (b, x, p), the Gamma component g on the
  // SIMT lanes. Loops are read as loop[x][c][p][a]: element (a, c) of
  // slice p sits at column offset c * nmom * Nsc.
  void CloseSites(int nmom1, int nmom2, int nb)
  {
    const ClosePair    *pd  = &pair_buf[0];
    const GammaColumns *g1t = &gamma1_buf[0], *g2t = &gamma2_buf[0];
    scalar *part = part_buf.data();
    int lnxyz = nxyz, lNsc = Nsc, lng = ng, lnm1 = nmom1, lnm2 = nmom2;
    size_t nout = (size_t)nb * nxyz * nmom1;

    accelerator_for(idx, nout, lng, {
#ifdef GRID_SIMT
      {
        int g = acceleratorSIMTlane(lng);
#else
        for (int g = 0; g < lng; g++) {
#endif
        size_t r = idx;
        int p  = r % lnm1;  r /= lnm1;
        int x  = r % lnxyz; r /= lnxyz;
        int b  = (int)r;
        int p2 = (lnm2 == 1) ? 0 : p;

        GammaLoop A{pd[b].loop1 + ((size_t)x * lNsc * lnm1 + p)  * lNsc,
                    (size_t)lnm1 * lNsc, g1t[g]};
        GammaLoop B{pd[b].loop2 + ((size_t)x * lNsc * lnm2 + p2) * lNsc,
                    (size_t)lnm2 * lNsc, g2t[g]};

        scalar *out = part + (idx * lng + g) * 4;
        out[0] = TraceTrace(A, B);
        out[1] = TraceProduct(A, B);
        out[2] = SpinTraceMix(A, B);
        out[3] = ColourTraceMix(A, B);
      }
    });
  }

  // Sum the per-site terms over local sites and the components of each
  // Gamma pair, one thread per (b, p, ig, sort), into the slab.
  void CloseSum(int nmom1, int nb)
  {
    const ClosePair *pd = &pair_buf[0];
    const int *go = &gOff_buf[0];
    const scalar *part = part_buf.data();
    scalar *slab = corr_slab.data();
    int lnxyz = nxyz, lng = ng, lnm1 = nmom1, lnP = nPairs;
    int lnTau = nTau, lnSep = nSep, lnC = nMomC;
    size_t nout = (size_t)nb * nmom1 * nPairs * 4;

    accelerator_for(idx, nout, 1, {
      size_t r = idx;
      int so = r % 4;    r /= 4;
      int ig = r % lnP;  r /= lnP;
      int p  = r % lnm1; r /= lnm1;
      int b  = (int)r;

      scalar sum = 0.0;
      for (int x = 0; x < lnxyz; x++) {
        const scalar *q = part + (((size_t)b * lnxyz + x) * lnm1 + p) * lng * 4 + so;
        for (int g = go[ig]; g < go[ig + 1]; g++) sum += q[(size_t)g * 4];
      }
      size_t o = ((((size_t)pd[b].t * lnTau + pd[b].tau) * lnSep + pd[b].sep) * lnC
                  + pd[b].p0 + p) * lnP + ig;
      slab[o * 4 + so] += sum;
    });
  }

  // Close every pair into the slab, maxBatches pairs at a time. Loop 2
  // has nmom2 == nmom1 (p paired with p) or nmom2 == 1 (broadcast). A
  // chunk may not repeat a slab entry (t, tau, sep, p0 + p).
  //
  // timings[0] accumulates the per-site kernel, timings[1] the sum.
  void Close(int nmom1, int nmom2, const std::vector<ClosePair> &pairs,
             std::array<double, 2> *timings = nullptr)
  {
    GRID_ASSERT(ng > 0);
    GRID_ASSERT(nmom1 > 0 && nmom1 <= sz.maxNmom);
    GRID_ASSERT(nmom2 == 1 || nmom2 == nmom1);
    for (const auto &q : pairs) {
      GRID_ASSERT(q.t >= 0 && q.t < nt);
      GRID_ASSERT(q.sep >= 0 && q.sep < nSep);
      GRID_ASSERT(q.tau >= 0 && q.tau <= tseps[q.sep]);
      GRID_ASSERT(q.p0 >= 0 && q.p0 + nmom1 <= nMomC);
      GRID_ASSERT(q.loop1 != nullptr && q.loop2 != nullptr);
    }

    for (size_t s = 0; s < pairs.size(); s += sz.maxBatches) {
      int nb = (int)std::min(pairs.size() - s, (size_t)sz.maxBatches);
      for (int i = 0; i < nb; i++)
        for (int j = 0; j < i; j++) {
          const auto &a = pairs[s + i], &b = pairs[s + j];
          GRID_ASSERT(a.t != b.t || a.tau != b.tau || a.sep != b.sep
                      || std::abs(a.p0 - b.p0) >= nmom1);
        }
      FitTable(pair_buf, nb);
      acceleratorCopyToDevice((void *)&pairs[s], &pair_buf[0], nb * sizeof(ClosePair));
      double dt;

      dt = -usecond();
      CloseSites(nmom1, nmom2, nb);
      dt += usecond();
      if (timings) (*timings)[0] += dt;

      dt = -usecond();
      CloseSum(nmom1, nb);
      dt += usecond();
      if (timings) (*timings)[1] += dt;
    }
  }

  // Complete the slab across ranks, as A2ASpatialSum::SumRing: a ring
  // reduce over the spatial ranks sharing this t coordinate (partial site
  // sums of the same entries), then a ring gather along t (pure movement).
  // result is [nt_global][nTau][nSep][nMomC][nPairs][4] on every rank,
  // operator time T = ct * nt + t.
  //
  // timings[0] spatial reduce, [1] temporal gather, [2] device->host.
  void CloseRing(std::vector<ComplexD> &result, std::array<double, 3> *timings = nullptr)
  {
    static_assert(std::is_same<scalar, ComplexD>::value,
                  "A2AModeSum::CloseRing requires a ComplexD scalar");
    GRID_ASSERT(ng > 0);

    int nd = grid->Nd();
    int ct = grid->ThisProcessorCoor()[nd - 1];
    int Pt = grid->ProcessorGrid()[nd - 1];
    GRID_ASSERT(grid->LocalStarts()[nd - 1] == ct * nt);

    uint64_t slabWords = SlabWords();
    uint64_t outWords  = (uint64_t)Pt * slabWords;
    if (tile_buf.size() < outWords) tile_buf.resize(outWords);
    scalar *tile_p = tile_buf.data();
    scalar *slab_p = tile_p + (uint64_t)ct * slabWords;
    acceleratorCopyDeviceToDevice(corr_slab.data(), slab_p, slabWords * sizeof(scalar));
    double dt;

    dt = -usecond();
    CartesianRingAllReduce(grid, slab_p, slabWords, nd - 1);
    dt += usecond();
    if (timings) (*timings)[0] += dt;

    dt = -usecond();
    CartesianRingAllGather(grid, tile_p, slabWords, nd - 1);
    dt += usecond();
    if (timings) (*timings)[1] += dt;

    dt = -usecond();
    result.resize(outWords);
    acceleratorCopyFromDevice(tile_p, result.data(), outWords * sizeof(scalar));
    dt += usecond();
    if (timings) (*timings)[2] += dt;
  }
};

/*
  A2AMatrixProduct

  Products of all-to-all meson-field slices sharing one right factor:

    C_s = A_s R,   s = 0 .. nS-1

  R is one slice (nW x nV): rows the dense W modes (nLow + nHit*Nsc), cols
  the expanded V modes. Each A_s (nW x nW) is another slice already cut to
  the columns that meet R's dense W -- its low modes and the high block at
  R's time -- so the summed index is R's row index. The nS products of one
  R are one GEMM with the A_s stacked into an nS*nW x nW operand.

  Memory layout (all C row-major):
    A_buf   [nS][nW][nW]    PackLeft(s, host)
    R_buf   [nW][nV]        PackRight(host)
    C_buf   [nS][nW][nV]    Unpack(s, host)

  Multiply(C) writes the products to the caller's device memory C instead,
  in C_buf's layout, as BlockCyclicSumma writes into
  BlockCyclicMatrix::LocalWindow: a product consumed on the device, such as
  a stack of A2AModeSum::MesonFieldWindow, never visits the host. C_buf is
  allocated by the first Multiply(), so a caller that only uses Multiply(C)
  never holds it.

  BLAS is column-major, which reads each row-major buffer as its transpose,
  so Multiply computes C^T = R^T A^T with R as the first operand:
  m = nV, n = nS*nW, k = nW, and every leading dimension is the natural one
  -- no repacking.

  Nothing is reduced or communicated: each product is complete on the rank
  that holds R.

  Usage: Allocate once. Per right factor: PackRight, PackLeft for each s,
  then Multiply and Unpack for each s, or Multiply(C). Deallocate undoes
  Allocate.
*/

template<class scalar>
class A2AMatrixProduct
{
public:
  int nW, nV, nS;

  // GEMM operands and output, and the one-entry pointer tables gemmBatched
  // reads them through. A and R never move after Allocate, so their tables
  // are written once; the C table is aimed by each Multiply.
  deviceVector<scalar>   A_buf;
  deviceVector<scalar>   R_buf;
  deviceVector<scalar>   C_buf;
  deviceVector<scalar *> A_ptrs;
  deviceVector<scalar *> R_ptrs;
  deviceVector<scalar *> C_ptrs;

  A2AMatrixProduct() : nW(0), nV(0), nS(0) {}

  // Return every buffer to the allocator, leaving the object as constructed.
  void Deallocate(void)
  {
    nW = 0; nV = 0; nS = 0;
    for (auto *v : {&A_buf, &R_buf, &C_buf}) { v->resize(0); v->shrink_to_fit(); }
    for (auto *v : {&A_ptrs, &R_ptrs, &C_ptrs}) { v->resize(0); v->shrink_to_fit(); }
  }

  // Size the buffers for nS products of nW x nV slices and aim the tables.
  void Allocate(int _nW, int _nV, int _nS)
  {
    GRID_ASSERT(_nW > 0 && _nV > 0 && _nS > 0);
    nW = _nW; nV = _nV; nS = _nS;
    A_buf.resize((size_t)nS * nW * nW);
    R_buf.resize((size_t)nW * nV);
    A_ptrs.resize(1);
    R_ptrs.resize(1);
    C_ptrs.resize(1);

    scalar *a = A_buf.data(), *r = R_buf.data();
    acceleratorPut(A_ptrs[0], a);
    acceleratorPut(R_ptrs[0], r);
  }

  // R from a contiguous row-major nW x nV host matrix.
  void PackRight(const scalar *host)
  {
    acceleratorCopyToDevice((void *)host, R_buf.data(), (size_t)nW * nV * sizeof(scalar));
  }

  // A_s from a contiguous row-major nW x nW host matrix.
  void PackLeft(int s, const scalar *host)
  {
    GRID_ASSERT(s >= 0 && s < nS);
    acceleratorCopyToDevice((void *)host, A_buf.data() + (size_t)s * nW * nW,
                            (size_t)nW * nW * sizeof(scalar));
  }

  // C_s = A_s R into nS*nW*nV scalars of device memory at C.
  void Multiply(scalar *C)
  {
    GRID_ASSERT(C != nullptr);
    acceleratorPut(C_ptrs[0], C);
    GridBLAS BLAS;
    BLAS.gemmBatched(GridBLAS_OP_N, GridBLAS_OP_N, nV, nS * nW, nW,
                     scalar(1.0), R_ptrs, A_ptrs, scalar(0.0), C_ptrs);
    BLAS.synchronise();
  }

  // C_s = A_s R into C_buf, for Unpack.
  void Multiply(void)
  {
    size_t words = (size_t)nS * nW * nV;
    if (C_buf.size() < words) C_buf.resize(words);
    Multiply(C_buf.data());
  }

  // C_s into a contiguous row-major nW x nV host matrix.
  void Unpack(int s, scalar *host)
  {
    GRID_ASSERT(s >= 0 && s < nS);
    GRID_ASSERT(C_buf.size() >= (size_t)nS * nW * nV);
    acceleratorCopyFromDevice(C_buf.data() + (size_t)s * nW * nV, host,
                              (size_t)nW * nV * sizeof(scalar));
  }

  // Flops of one Multiply, a complex multiply-add counted as 8.
  double Flops(void) const
  {
    return 8.0 * nS * nW * (double)nW * nV;
  }
};

NAMESPACE_END(Grid);
