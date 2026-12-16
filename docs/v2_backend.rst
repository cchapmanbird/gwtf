The v2 compiled backend
=======================

From version 2, the numerical work in ``pygwtf`` is done by a compiled
C++/HIP core rather than numba. The public Python interface
(:class:`~pygwtf.generator.AnalyticTimeFrequencyWaveform`) is largely the
same as before. This page describes how the backend is organised, and
how to extend it.

Architecture
------------

.. code-block:: text

   Python (pygwtf/)                         compiled core (src/cpp/)
   ---------------------------------        ------------------------------------------
   generator.py / multimode.py              bindings/module.cpp  (nanobind, DLPack)
     - array-API inputs -> backend arrays       -> validates arrays, fills POD args
     - allocates every output (NumPy/CuPy)   include/gwtf/api.hpp  (run_* entry points)
     - noise preparation, precision          cpu/cpu_ops.cpp       serial host loop
     - converts outputs to the input format  gpu/gpu_ops.hip       HIP kernels (CUDA via shim)
                                             include/gwtf/ops.hpp  shared pipeline
                                               models -> response -> Fresnel window -> sink

*  Outputs are allocated with NumPy (CPU) or CuPy
  (GPU) and handed to the extension zero-copy. 
  GPU kernels are launched on CuPy's current stream.
* Parameters, data and noise may be NumPy, CuPy, PyTorch, JAX or any 
  DLPack-capable array. Results are returned in the format of the inputs.
* All models -- analytic or numerical -- go through the same pipeline in 
``ops.hpp``. A source produces a per-segment mode track 
  (phase, frequency, fdot, amplitude) in double precision; a response 
  (TT polarisations or TDI-2 A/E/T) turns each mode
  into channel coefficients; and a *sink* either writes the waveform or accumulates
  ``<d|h>`` and ``<h|h>``.
* One task per (source, time segment): one GPU thread each, or one loop iteration 
  on the CPU. Unlike v1 (one thread per source), this keeps the GPU busy even for a 
  single source.

Building
--------

``pip install .`` (or ``pip install -e . --no-build-isolation`` for
development) builds the extensions with CMake via ``scikit-build-core``.
A C++17 compiler is required for the CPU backend. The GPU backend is
selected with the ``GWTF_GPU`` environment variable:

=========  ===============================================================
``AUTO``   (default) CUDA if ``nvcc`` is found, else HIP if ``hipcc`` is
           found, else CPU only.
``CUDA``   NVIDIA. Architectures from ``CMAKE_CUDA_ARCHITECTURES`` /
           ``CUDAARCHS`` (default: the GPU of the build machine, ``native``).
``HIP``    AMD/ROCm. Set ``CMAKE_HIP_ARCHITECTURES`` (e.g. ``gfx90a``).
``OFF``    CPU backend only.
=========  ===============================================================

For example::

    GWTF_GPU=HIP CMAKE_HIP_ARCHITECTURES=gfx90a pip install .
    CUDAARCHS="80;90" pip install .

Precision
---------

``precision="single"`` (the default) is the fast path; ``precision="double"``
keeps float64 throughout.

* Mode phases reach 1e7--1e10 rad, so the phase and frequency of the analytic
  model (and numerical tracks) stay in float64. The frequency derivative only
  enters the Fresnel kernel, so in single precision analytic models evaluate
  it in float32 (``track<Real>``, see ``model_base.hpp``).
* The mode phase and the ``f T`` term are reduced modulo 2 pi in double; 
  frequencies enter the per-bin arithmetic as offsets from the nearest bin. 
  Single precision only ever sees O(1)-cycle quantities, suppressing round-off.
* Far from the track, the Fresnel arguments are large and the quadratic phase 
  ``pi fdot delta^2`` and the Fresnel phase ``pi v^2 / 2`` are individually huge 
  but cancel. The kernel uses the asymptotic branch of the Fresnel approximation 
  to combine them analytically (see ``fresnel.hpp``), which is algebraically identical 
  to v1 but keeps float32 accurate.

Measured against v2 double precision, single-precision waveforms agree to
~2e-5 of the peak and segment-summed statistics to ~1e-6.

On GPUs with few float64 units (e.g. the L40S, at 1/64 of the float32 rate),
the single-precision path is limited by the float64 model evaluation, done
once per (source, segment): the float32 per-bin work is hidden behind it, so
a wider ``kernel_width`` costs almost nothing. ``tools/translate_pn.py``
therefore rewrites the PN series to avoid float64 divisions and
transcendentals (reciprocal multiplications, shared logarithms, ``cbrt``
instead of ``pow``); hand-written model code should do the same.

Adding an analytic model
------------------------

1. Write ``src/cpp/include/gwtf/models/<name>.hpp`` implementing the model
   concept documented in ``model_base.hpp``: a struct with static
   ``compute_derived`` (unit conversion and derived parameters, in place),
   ``time_bounds``, ``load`` (per-source state), ``track`` (phase, f, fdot,
   amplitude at time t) and ``ylm`` (spherical harmonics per mode). Use
   ``taylort2ecc.hpp`` as a template. Long PN expressions can be translated
   from Python with ``tools/translate_pn.py``.
2. Add it to ``GWTF_ANALYTIC_MODELS`` in ``models/registry.hpp`` with a new id
   and rebuild.
3. Subclass :class:`pygwtf.models.AnalyticModel` with ``kernel_name`` equal to
   the C++ ``name`` and the parameter names in the order of the C++ indices.
   The constructor checks the parameter counts against the compiled model.

Models with several harmonics set ``n_modes`` accordingly; statistics then
include cross-mode terms automatically.

Numerical multi-mode sources
----------------------------

:class:`pygwtf.multimode.MultipleHarmonicTimeFrequencyWaveform` takes
per-segment tracks ``(n_sources, n_modes, nT, 4)`` of ``(amp, phi, f, fdot)``
and spherical harmonics ``(n_sources, n_modes, 2)`` instead of a model, so
any code can drive the same kernels (``AnalyticTimeFrequencyWaveform.tracks``
produces this format from an analytic model). Entries with non-finite values,
zero amplitude or ``f <= 0`` are skipped, and ``fdot`` may be negative.
Statistics are those of the summed signal, cross-mode terms included; up to
``max_fused_modes`` (16) modes are fused in one kernel, larger counts fall
back to generating the waveform and taking dense inner products (to be improved!).

``cross_terms=False`` treats the modes as independent
(``<h|h> = sum_m <h_m|h_m>``; ``<d|h>`` is unchanged) and evaluates the
statistic with one thread per (source, mode, segment), accumulated
atomically, with no limit on the mode count. Cross terms are exactly zero
for modes more than about ``2 * kernel_width`` bins apart. For closer modes
they are a few per cent of ``<h|h>`` per segment, and typically 1e-4 to 1e-3
once summed over segments (more if the spacing stays near a whole number of
bins), so only drop them when that is acceptable.

Global-fit mode
---------------

A global fit computes ``n_sources = n_walkers x n_temps`` inner products per call,
each as a function of individual residuals and/or noises. ``channels`` and the
noise (``psds`` or ``invC``) can each carry a leading ``n_walkers`` axis,
independently (e.g. per-walker residuals with one common PSD), and
``data_indices`` (shape ``(n_sources,)``) indicates the walker of each source::

    idx = np.tile(np.arange(n_walkers), n_temps)   # walker-fastest layout
    gen = AnalyticTimeFrequencyWaveform(Model, config, tdi_type=2,
                                        psds=psds_per_walker, gf_mode=True)
    for step in sampler:
        stat = gen(params, channels=residuals,
                   data_indices=idx, compute_statistic=True)
        ...
        gen.psds = new_psds   # after a noise update: refreshes the weights

``params`` is one dict holding the model parameters and, for TDI, the
response parameters ``pol``, ``ecliptic_long`` and ``ecliptic_lat`` (``cosi``
is shared); keys a generator does not need are ignored. Passing
``data_indices`` is what selects per-walker data.

Memory traffic per call is kept to what changes:

* Data are read in place when they are C-contiguous in the compute precision
  (complex64 for ``precision="single"``): the single-precision rescaling
  (weights / s^2, amplitudes and data times s) is applied inside the kernels
  rather than to a copy of the data. Otherwise one cast copy is made.
* Noise weights are prepared into the output dtype and cached for the stored arrays 
  until they are reassigned. Noise passed at call time is prepared each call.

Semi-coherent statistic
-----------------------

With ``N_seg``, a statistic call returns the semi-coherent statistic of
arXiv:2510.19047 (Eq. 8) per source, as float64::

    Upsilon = sum_n |<d|h>_n|^2 / <h|h>_n

where ``<.|.>_n`` sums the tranches of segment ``n``. The segments split each
source's own in-band tranches ``[seg_start, seg_end]`` (``segment_indices``),
so a source that leaves the band early has shorter segments than one that
lasts the whole observation. ``N_seg=1`` is the coherent
``|<d|h>|^2 / <h|h>``.

* ``segment_split="spread"`` (default): with ``L`` in-band tranches, segment
  ``n`` covers ``[n L // N_seg, (n + 1) L // N_seg)``, so every tranche is
  used and lengths differ by at most one.
* ``segment_split="truncate"``: the v1 convention, ``L // N_seg`` tranches
  each, and the last ``L % N_seg`` dropped.

Segments with ``<h|h>_n = 0`` (including the empty segments when
``L < N_seg``) contribute nothing. The reduction is a separate, cheap step 
after the per-tranche statistic kernel (one task per source and segment), 
so it works unchanged for global-fit calls, for multi-mode sources 
(whose in-band range is taken from the tracks, or passed as ``segment_ranges``) 
and, through ``semi_coherent_statistic``, for any statistic array.

Not yet implemented (extension points)
--------------------------------------

* **Runtime (JIT) models**: the headers avoid heavy std dependencies so they
  could be compiled with hipRTC/NVRTC in future.
