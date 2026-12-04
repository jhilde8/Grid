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
    2. L_p^{ac}(x)    = sum_i V_i^a(x) Mid_p[x][c][i]         (per site)

  Step 1 is split by V rows into a low (i < nLowV) and a high part, each a
  batched GEMM over the batch list. Step 2 is then the sum of a low and a
  high contribution, which is what lets V low be packed once and shared by
  every hadron time while only the high block changes with th. Step 2
  comes in two variants kept for timing:

    LoopGemm    batched GEMM over (batch, site), M = Nsc, N = Nsc*nmom,
                K = nLowV then nHighV accumulated on top
    LoopKernel  one accelerator_for over the same output, plain sums

  The resident objects, each its own device buffer, are

    VLow_buf          the V low modes, packed once
    VHigh_bufs[v]     the V high block of one hadron time
    W_bufs[w]         one W set (light, strange), conjugated
    MF_bufs[m]        one whole meson-field stack as read from disk
    PiL_bufs[pi]      a stack cut to one (t, th) pair, rows i <  nLowV
    PiH_bufs[pi]      the same cut, rows i >= nLowV

  and a batch names the ones it reads by index (vIndex, wIndex, piIndex).
  The caller decides what each index holds, e.g. the V high block of th in
  VHigh_bufs[th % nVHigh] as the hadron-time window slides.

  Memory layout (all C row-major, Nsc = 12 for a SpinColourVector):
    VLow_buf      [nt][nxyz][nLowV][Nsc]            site-major
    VHigh_bufs[v] [nt][nxyz][nHighV][Nsc]           site-major
    W_bufs[w]     [nt][K][nxyz][Nsc]                conjugated
    MF_bufs[m]    [p][rows][cols]                   verbatim from host
    PiL_bufs[pi]  [p][nLowV][K]
    PiH_bufs[pi]  [p][nHighV][K]
    MidL_buf      [b][nxyz][Nsc][nmom][nLowV]       step-1 output, low rows
    MidH_buf      [b][nxyz][Nsc][nmom][nHighV]      step-1 output, high rows
    loop          [nxyz][Nsc][nmom][Nsc]            caller's, loop[x][c][p][a]

  These layouts let both steps run through gemmBatched with its fixed
  leading dimensions and no repack between them; see Step1 and LoopGemm
  for the operand mapping. K is per W set (light and strange low mode
  counts differ), so batches are grouped by wIndex, one GEMM each.

  Usage: Allocate once. PackVLow once, PackW once per W set, PackVHigh per
  hadron-time block, LoadMesonField per hadron time (the whole stack is
  reused for every operator time), CutMesonField per (t, th) pair, then
  Compute with the batch list. The caller owns the loop storage, so it can
  keep a window of loops resident across Compute calls for the closer.
  Deallocate undoes Allocate.
*/

enum class A2AModeSumStep2 { LoopGemm, LoopKernel };

struct A2AModeSumSizes
{
  int nLowV;      // V low modes
  int nHighV;     // V high modes at one hadron time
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

  GridBase *grid;
  int nt, nxyz, Nsc;
  int nI;
  A2AModeSumSizes sz;

  // Sizes recorded by the packs: K of each W set and each cut stack, the
  // stack depth of each cut, and the shape of each whole stack.
  std::vector<int> wK, piK, piNmom;
  std::vector<int> mfRows, mfCols, mfNmom;

  deviceVector<scalar>              VLow_buf;
  std::vector<deviceVector<scalar>> VHigh_bufs;
  std::vector<deviceVector<scalar>> W_bufs;
  std::vector<deviceVector<scalar>> MF_bufs;
  std::vector<deviceVector<scalar>> PiL_bufs;
  std::vector<deviceVector<scalar>> PiH_bufs;
  deviceVector<scalar>              MidL_buf;
  deviceVector<scalar>              MidH_buf;

  // Base pointer of each indexed buffer, on device, so the table-building
  // kernels can resolve a batch's indices. The buffers never move after
  // Allocate, so these are written once.
  deviceVector<scalar *> VHigh_base, W_base, PiL_base, PiH_base;

  // gemmBatched pointer tables, named after the buffer they point into.
  // Step 1 has one entry per batch, step 2 (Site) one per (batch, site).
  // gemmBatched takes the batch count from the table size, so each is
  // resized to the call's count.
  deviceVector<scalar *> PiL_ptrs, PiH_ptrs, W_ptrs, MidL_ptrs, MidH_ptrs;
  deviceVector<scalar *> VLowSite_ptrs, VHighSite_ptrs;
  deviceVector<scalar *> MidLSite_ptrs, MidHSite_ptrs, LoopSite_ptrs;

  deviceVector<Batch> batch_buf;
  deviceVector<int>   cutRows_buf, cutCols_buf;

  GridBase          *map_grid;
  deviceVector<int>  t_map;
  deviceVector<int>  xyz_map;

  A2AModeSum() : grid(nullptr), nt(0), nxyz(0), Nsc(0), nI(0), sz{}, map_grid(nullptr) {}

  void Deallocate(void)
  {
    grid = nullptr; map_grid = nullptr;
    nt = 0; nxyz = 0; Nsc = 0; nI = 0;
    sz = A2AModeSumSizes{};
    for (auto *v : {&wK, &piK, &piNmom, &mfRows, &mfCols, &mfNmom}) v->clear();
    for (auto *v : {&VHigh_bufs, &W_bufs, &MF_bufs, &PiL_bufs, &PiH_bufs}) {
      v->clear(); v->shrink_to_fit();
    }
    for (auto *v : {&VLow_buf, &MidL_buf, &MidH_buf}) {
      v->resize(0); v->shrink_to_fit();
    }
    for (auto *v : {&VHigh_base, &W_base, &PiL_base, &PiH_base,
                    &PiL_ptrs, &PiH_ptrs, &W_ptrs, &MidL_ptrs, &MidH_ptrs,
                    &VLowSite_ptrs, &VHighSite_ptrs,
                    &MidLSite_ptrs, &MidHSite_ptrs, &LoopSite_ptrs}) {
      v->resize(0); v->shrink_to_fit();
    }
    for (auto *v : {&cutRows_buf, &cutCols_buf, &t_map, &xyz_map}) {
      v->resize(0); v->shrink_to_fit();
    }
    batch_buf.resize(0); batch_buf.shrink_to_fit();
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
  // at maxBatches * nxyz * Nsc * maxNmom * (nLowV + nHighV) scalars.
  void Allocate(GridBase *_grid, const A2AModeSumSizes &_sz)
  {
    grid = _grid;
    sz   = _sz;
    nI   = sz.nLowV + sz.nHighV;
    GRID_ASSERT(sz.nLowV >= 0 && sz.nHighV > 0);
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
    PiL_bufs.resize(sz.nPi);
    PiH_bufs.resize(sz.nPi);
    for (auto &b : PiL_bufs) b.resize((size_t)sz.maxNmom * sz.nLowV * sz.maxK);
    for (auto &b : PiH_bufs) b.resize((size_t)sz.maxNmom * sz.nHighV * sz.maxK);
    MidL_buf.resize((size_t)sz.maxBatches * nxyz * Nsc * sz.maxNmom * sz.nLowV);
    MidH_buf.resize((size_t)sz.maxBatches * nxyz * Nsc * sz.maxNmom * sz.nHighV);

    PutBases(VHigh_bufs, VHigh_base);
    PutBases(W_bufs,     W_base);
    PutBases(PiL_bufs,   PiL_base);
    PutBases(PiH_bufs,   PiH_base);

    wK.assign(sz.nW, 0);
    piK.assign(sz.nPi, 0);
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

  // A whole meson-field stack, one contiguous row-major nRows x nCols host
  // matrix per p, copied verbatim. Loaded once per hadron time and cut for
  // every operator time by CutMesonField.
  void LoadMesonField(int mfIndex, const std::vector<const scalar *> &mats, int nRows, int nCols)
  {
    GRID_ASSERT(mfIndex >= 0 && mfIndex < sz.nMF);
    int nmom = (int)mats.size();
    GRID_ASSERT(nmom > 0 && nmom <= sz.maxNmom);
    GRID_ASSERT(nRows > 0 && nRows <= sz.maxMFRows && nCols > 0 && nCols <= sz.maxMFCols);
    mfRows[mfIndex] = nRows;
    mfCols[mfIndex] = nCols;
    mfNmom[mfIndex] = nmom;
    size_t words = (size_t)nRows * nCols;
    for (int p = 0; p < nmom; p++)
      acceleratorCopyToDevice(mats[p], MF_bufs[mfIndex].data() + p * words, words * sizeof(scalar));
  }

  // Cut a whole stack to one (t, th) pair: Pi_p[i][k] = MF_p[rows[i]][cols[k]],
  // rows in V pack order (low, then the high block at th), cols in W pack
  // order (low, then the high block at t). Rows i < nLowV go to PiL_bufs.
  void CutMesonField(int piIndex, int mfIndex, const std::vector<int> &rows, const std::vector<int> &cols)
  {
    GRID_ASSERT(piIndex >= 0 && piIndex < sz.nPi);
    GRID_ASSERT(mfIndex >= 0 && mfIndex < sz.nMF && mfNmom[mfIndex] > 0);
    int K = (int)cols.size();
    GRID_ASSERT((int)rows.size() == nI);
    GRID_ASSERT(K > 0 && K <= sz.maxK);
    for (int r : rows) GRID_ASSERT(r >= 0 && r < mfRows[mfIndex]);
    for (int c : cols) GRID_ASSERT(c >= 0 && c < mfCols[mfIndex]);
    piK[piIndex]    = K;
    piNmom[piIndex] = mfNmom[mfIndex];

    FitTable(cutRows_buf, nI);
    FitTable(cutCols_buf, K);
    acceleratorCopyToDevice(&rows[0], &cutRows_buf[0], nI * sizeof(int));
    acceleratorCopyToDevice(&cols[0], &cutCols_buf[0], K * sizeof(int));

    const scalar *mf = MF_bufs[mfIndex].data();
    scalar *piL = PiL_bufs[piIndex].data();
    scalar *piH = PiH_bufs[piIndex].data();
    const int *cr = &cutRows_buf[0];
    const int *cc = &cutCols_buf[0];
    int    lnI = nI, lL = sz.nLowV, lK = K;
    size_t rowsMF = mfRows[mfIndex], colsMF = mfCols[mfIndex];
    size_t nout = (size_t)mfNmom[mfIndex] * nI * K;

    accelerator_for(idx, nout, 1, {
      int    k = idx % lK;
      size_t r = idx / lK;
      int    i = r % lnI;
      size_t p = r / lnI;
      scalar v = mf[(p * rowsMF + cr[i]) * colsMF + cc[k]];
      if (i < lL) piL[(p * lL + i) * lK + k] = v;
      else        piH[(p * (lnI - lL) + (i - lL)) * lK + k] = v;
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
  //   C[m x n] = A^T * B^T,  m = nmom*nPart, n = nxyz*Nsc, k = K
  //   A = Pi rows of this part, read as C row-major [p][i][K]  (lda = K)
  //   B = conj W at t,          read as C row-major [K][xyz][sc] (ldb = n)
  //   C written as C row-major [xyz][sc][p][i]                 (ldc = m)
  // so per site the output is an nPart x (Nsc*nmom) column-major block
  // with ld = nPart, which is what LoopGemm reads as its B operand.
  void Step1(int nmom, int K, int nb)
  {
    GridBLAS BLAS;
    for (auto *v : {&PiL_ptrs, &PiH_ptrs, &W_ptrs, &MidL_ptrs, &MidH_ptrs}) FitTable(*v, nb);

    scalar **piL = &PiL_ptrs[0], **piH = &PiH_ptrs[0], **w = &W_ptrs[0];
    scalar **mL = &MidL_ptrs[0], **mH = &MidH_ptrs[0];
    scalar *const *piLb = &PiL_base[0], *const *piHb = &PiH_base[0], *const *wb = &W_base[0];
    scalar *midL = MidL_buf.data(), *midH = MidH_buf.data();
    const Batch *bd = &batch_buf[0];
    size_t tStr  = (size_t)K * nxyz * Nsc;
    size_t mLStr = (size_t)nxyz * Nsc * sz.maxNmom * sz.nLowV;
    size_t mHStr = (size_t)nxyz * Nsc * sz.maxNmom * sz.nHighV;

    accelerator_for(b, nb, 1, {
      piL[b] = piLb[bd[b].piIndex];
      piH[b] = piHb[bd[b].piIndex];
      w[b]   = wb[bd[b].wIndex] + bd[b].t * tStr;
      mL[b]  = midL + b * mLStr;
      mH[b]  = midH + b * mHStr;
    });

    int n = nxyz * Nsc;
    if (sz.nLowV > 0)
      BLAS.gemmBatched(GridBLAS_OP_T, GridBLAS_OP_T, nmom * sz.nLowV, n, K,
                       scalar(1.0), PiL_ptrs, W_ptrs, scalar(0.0), MidL_ptrs);
    BLAS.gemmBatched(GridBLAS_OP_T, GridBLAS_OP_T, nmom * sz.nHighV, n, K,
                     scalar(1.0), PiH_ptrs, W_ptrs, scalar(0.0), MidH_ptrs);
    BLAS.synchronise();
  }

  // Step 2 as batched GEMM over (batch, site), BLAS column-major:
  //   C[Nsc x Nsc*nmom] = A * B,  k = nPart
  //   A = V at (t, xyz), read as C row-major [i][a]           (lda = Nsc)
  //   B = step-1 block,  read as C row-major [c][p][i]        (ldb = nPart)
  //   C = loop at xyz,   written as C row-major [c][p][a]     (ldc = Nsc)
  // The high part accumulates onto the low part with beta = 1.
  void LoopGemm(int nmom, int nb)
  {
    GridBLAS BLAS;
    size_t nbx = (size_t)nb * nxyz;
    for (auto *v : {&VLowSite_ptrs, &VHighSite_ptrs, &MidLSite_ptrs, &MidHSite_ptrs, &LoopSite_ptrs})
      FitTable(*v, nbx);

    scalar **vL = &VLowSite_ptrs[0], **vH = &VHighSite_ptrs[0];
    scalar **mL = &MidLSite_ptrs[0], **mH = &MidHSite_ptrs[0], **lp = &LoopSite_ptrs[0];
    scalar *const *vhb = &VHigh_base[0];
    scalar *vlow = VLow_buf.data(), *midL = MidL_buf.data(), *midH = MidH_buf.data();
    const Batch *bd = &batch_buf[0];
    int lnxyz = nxyz, lNsc = Nsc, lL = sz.nLowV, lH = sz.nHighV, lnmom = nmom;
    size_t mLStr = (size_t)nxyz * Nsc * sz.maxNmom * sz.nLowV;
    size_t mHStr = (size_t)nxyz * Nsc * sz.maxNmom * sz.nHighV;

    accelerator_for(idx, nbx, 1, {
      int    b   = idx / lnxyz;
      int    x   = idx % lnxyz;
      size_t row = (size_t)bd[b].t * lnxyz + x;
      vL[idx] = vlow + row * lL * lNsc;
      vH[idx] = vhb[bd[b].vIndex] + row * lH * lNsc;
      mL[idx] = midL + b * mLStr + (size_t)x * lNsc * lnmom * lL;
      mH[idx] = midH + b * mHStr + (size_t)x * lNsc * lnmom * lH;
      lp[idx] = bd[b].loop + (size_t)x * lNsc * lNsc * lnmom;
    });

    int n = Nsc * nmom;
    if (sz.nLowV > 0)
      BLAS.gemmBatched(GridBLAS_OP_N, GridBLAS_OP_N, Nsc, n, sz.nLowV,
                       scalar(1.0), VLowSite_ptrs, MidLSite_ptrs, scalar(0.0), LoopSite_ptrs);
    BLAS.gemmBatched(GridBLAS_OP_N, GridBLAS_OP_N, Nsc, n, sz.nHighV,
                     scalar(1.0), VHighSite_ptrs, MidHSite_ptrs,
                     scalar(sz.nLowV > 0 ? 1.0 : 0.0), LoopSite_ptrs);
    BLAS.synchronise();
  }

  // Step 2 as one kernel, one thread per output element (b, x, c, p, a),
  // the spin-colour index a on the SIMT lanes. Same output as LoopGemm up
  // to summation order.
  void LoopKernel(int nmom, int nb)
  {
    scalar *const *vhb = &VHigh_base[0];
    scalar *vlow = VLow_buf.data(), *midL = MidL_buf.data(), *midH = MidH_buf.data();
    const Batch *bd = &batch_buf[0];
    int lnxyz = nxyz, lNsc = Nsc, lL = sz.nLowV, lH = sz.nHighV, lnmom = nmom;
    size_t mLStr = (size_t)nxyz * Nsc * sz.maxNmom * sz.nLowV;
    size_t mHStr = (size_t)nxyz * Nsc * sz.maxNmom * sz.nHighV;
    size_t nout  = (size_t)nb * nxyz * Nsc * nmom;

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

        const scalar *VL = vlow + row * lL * lNsc + a;
        const scalar *ML = midL + b * mLStr + col * lL;
        const scalar *VH = vhb[bd[b].vIndex] + row * lH * lNsc + a;
        const scalar *MH = midH + b * mHStr + col * lH;

        scalar sum = 0.0;
        for (int i = 0; i < lL; i++) sum += VL[(size_t)i * lNsc] * ML[i];
        for (int i = 0; i < lH; i++) sum += VH[(size_t)i * lNsc] * MH[i];
        bd[b].loop[col * lNsc + a] = sum;
      }
    });
  }

  // Build the loop slice of every batch. Batches are grouped by wIndex
  // (one K per GEMM) and run maxBatches at a time; each chunk's batch list
  // is copied to the device once and every pointer table is built from it.
  // Every cut stack named must hold nmom meson fields cut to its W set's K.
  //
  // timings[0] accumulates step 1, timings[1] step 2 (tables included).
  void Compute(int nmom, const std::vector<Batch> &batches,
               A2AModeSumStep2 step2 = A2AModeSumStep2::LoopGemm,
               std::array<double, 2> *timings = nullptr)
  {
    GRID_ASSERT(grid != nullptr);
    GRID_ASSERT(nmom > 0 && nmom <= sz.maxNmom);
    for (const auto &b : batches) {
      GRID_ASSERT(b.t >= 0 && b.t < nt);
      GRID_ASSERT(b.vIndex >= 0 && b.vIndex < sz.nVHigh);
      GRID_ASSERT(b.wIndex >= 0 && b.wIndex < sz.nW);
      GRID_ASSERT(b.piIndex >= 0 && b.piIndex < sz.nPi);
      GRID_ASSERT(piK[b.piIndex] == wK[b.wIndex] && piNmom[b.piIndex] == nmom);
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
        Step1(nmom, wK[w], nb);
        dt += usecond();
        if (timings) (*timings)[0] += dt;

        dt = -usecond();
        if (step2 == A2AModeSumStep2::LoopGemm) LoopGemm(nmom, nb);
        else                                    LoopKernel(nmom, nb);
        dt += usecond();
        if (timings) (*timings)[1] += dt;
      }
    }
  }
};

NAMESPACE_END(Grid);
