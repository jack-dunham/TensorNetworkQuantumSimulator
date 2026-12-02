using MatrixAlgebraKit: DivideAndConquer, Householder, Jacobi, QRIteration, default_driver,
    diagview, eigh_full!, geqrf!, notrunc, qr_compact!, svd_compact!, svd_trunc!, truncerror,
    truncrank,
    ungqr!, uppertriangular!
using TensorOperations: TensorOperations as TO

_as_eltype(::Type{T}, x::AbstractArray) where {T} = eltype(x) === T ? x : convert.(T, x)

_slot(flat::AbstractArray, dims) =
    reshape(prod(dims) == length(flat) ? flat : view(flat, 1:prod(dims)), dims)

function _scratch_slot(own::AbstractArray, allocator, n = length(own))
    ttype = TO.tensoradd_type(eltype(own), own, ((1,), ()), false)
    return TO.tensoralloc(ttype, (n,), Val(true), allocator)
end

# cuTENSOR 2.7 rejects permutations from 2^30 elements (contractions from 2^31) when the last extent
# has no small factor (e.g. 317, 983), so outputs are written in blocks below 2^30 along that axis.
function _blocks(dst)
    n = size(dst, ndims(dst))
    return Iterators.partition(1:n, max(1, (2^30 - 1) ÷ (length(dst) ÷ n)))
end

function _step!(dst, A, pA, B, pB, pAB, backend, allocator)
    n, na, j = ndims(dst), length(pA[1]), TO.linearize(pAB)[ndims(dst)]
    for cols in _blocks(dst)
        a = j <= na ? selectdim(A, pA[1][j], cols) : A
        b = j <= na ? B : selectdim(B, pB[2][j - na], cols)
        cp = TO.allocator_checkpoint!(allocator)
        try
            TO.tensorcontract!(
                selectdim(dst, n, cols), a, pA, false, b, pB, false, pAB,
                TO.One(), TO.Zero(), backend, allocator
            )
        finally
            TO.allocator_reset!(allocator, cp)
        end
    end
    return dst
end

function absorb_into!(dst, src, mat, k, transposed, backend, allocator)
    N = ndims(src)
    c = N + 1
    IA = ntuple(i -> i == k ? c : i, N)
    IB = transposed ? (k, c) : (c, k)
    pA, pB, pAB = TO.contract_indices(IA, IB, ntuple(identity, N))
    return _step!(dst, src, pA, mat, pB, pAB, backend, allocator)
end

function bond_into!(dst, Q, R, backend, allocator)
    nq, nr = ndims(Q), ndims(R)
    c = nq + nr
    IA = ntuple(i -> i == nq ? c : i, nq)
    IB = ntuple(i -> i == 1 ? c : nq + i - 2, nr)
    pA, pB, pAB = TO.contract_indices(IA, IB, ntuple(identity, nq + nr - 2))
    return _step!(dst, Q, pA, R, pB, pAB, backend, allocator)
end

function qr_compact_inplace!(M::AbstractMatrix)
    m, n = size(M)
    k = min(m, n)
    driver = default_driver(Householder, M)
    M, tau = geqrf!(driver, M)
    R = similar(M, (k, n))
    copyto!(R, view(M, 1:k, 1:n))
    uppertriangular!(R)
    return ungqr!(driver, M, tau), R
end

function qr_forward!(own, scratch, A, perm, matrices, backend, allocator)
    tdims = ntuple(i -> size(A, perm[i]), ndims(A))
    cur = _slot(scratch, tdims)
    n = ndims(A)
    cp = TO.allocator_checkpoint!(allocator)
    try
        for cols in _blocks(cur)
            TO.tensoradd!(
                selectdim(cur, n, cols), selectdim(A, perm[n], cols), (perm, ()), false,
                TO.One(), TO.Zero(), backend, allocator
            )
        end
    finally
        TO.allocator_reset!(allocator, cp)
    end
    in_scratch = true
    for k in eachindex(matrices)
        dst = _slot(in_scratch ? own : scratch, tdims)
        absorb_into!(dst, cur, matrices[k], k, false, backend, allocator)
        cur, in_scratch = dst, !in_scratch
    end
    m = length(matrices)
    dims, qrdims = tdims[1:m], tdims[(m + 1):end]
    M = reshape(cur, prod(dims), prod(qrdims))
    inplace = size(M, 1) >= size(M, 2)
    Q, R = inplace ? qr_compact_inplace!(M) : qr_compact!(M)
    return reshape(Q, dims..., size(Q, 2)), reshape(R, size(R, 1), qrdims...),
        inplace ? in_scratch : nothing
end

# The inverse environments act on legs `Q` shares with the result, so they are absorbed into `Q`
# within the `own`/`scratch` slots; a grown bond then needs one fresh buffer rather than two.
function qr_backward!(own, scratch, Q, Rp, inv_matrices, q_in_scratch, backend, allocator)
    qdims = size(Q)
    to_own = isnothing(q_in_scratch) ? iseven(length(inv_matrices)) : q_in_scratch
    cur = Q
    for k in eachindex(inv_matrices)
        dst = _slot(to_own ? own : scratch, qdims)
        absorb_into!(dst, cur, inv_matrices[k], k, true, backend, allocator)
        cur, to_own = dst, !to_own
    end
    udims = (qdims[1:(end - 1)]..., size(Rp)[2:end]...)
    n = prod(udims)
    if n > length(own)
        # `cur` ends in `scratch` or is a separate `Q`, never in `own`, so `own` is freed before the
        # grown tensor is allocated and a growth step holds only the old scratch and the new tensor.
        free_scratch_buffer!(own)
        own = similar(scratch, n)
    end
    return bond_into!(_slot(own, udims), cur, Rp, backend, allocator)
end

const GRAM_BLOCKLENGTH = 2^25

_cut_axis(A, exclude) = argmax(i -> i in exclude ? -1 : size(A, i), 1:ndims(A))

_cut_ranges(A, j, blocklength) =
    Iterators.partition(axes(A, j), max(1, blocklength ÷ (length(A) ÷ size(A, j))))

_identity_perm(A) = (ntuple(identity, ndims(A)), ())

# Absorbs `mat` into axis `k` of `A`, overwriting `A` one block (cut along another axis) at a time.
function absorb_inplace!(A, k, mat, transposed, blocklength, backend, allocator)
    j = _cut_axis(A, (k,))
    ranges = _cut_ranges(A, j, blocklength)
    cp = TO.allocator_checkpoint!(allocator)
    try
        buf = _scratch_slot(A, allocator, length(selectdim(A, j, first(ranges))))
        for r in ranges
            a = selectdim(A, j, r)
            s = _slot(buf, size(a))
            absorb_into!(s, a, mat, k, transposed, backend, allocator)
            TO.tensoradd!(a, s, _identity_perm(a), false, TO.One(), TO.Zero(), backend, allocator)
        end
    finally
        TO.allocator_reset!(allocator, cp)
    end
    return A
end

# `G = A'A` with `A` read as a matrix whose columns are the `domain` axes, summed one block at a time.
function gram_matrix(A, domain, blocklength, backend, allocator)
    N, nd = ndims(A), length(domain)
    ddims = map(d -> size(A, d), domain)
    IA = ntuple(i -> (p = findfirst(==(i), domain); isnothing(p) ? i : N + p), N)
    IB = ntuple(i -> (p = findfirst(==(i), domain); isnothing(p) ? i : 2N + p), N)
    pA, pB, pAB = TO.contract_indices(IA, IB, (ntuple(p -> N + p, nd)..., ntuple(p -> 2N + p, nd)...))
    G = similar(A, (ddims..., ddims...))
    j = _cut_axis(A, domain)
    for (b, r) in enumerate(_cut_ranges(A, j, blocklength))
        a = selectdim(A, j, r)
        cp = TO.allocator_checkpoint!(allocator)
        try
            TO.tensorcontract!(
                G, a, pA, true, a, pB, false, pAB, TO.One(), b == 1 ? TO.Zero() : TO.One(),
                backend, allocator
            )
        finally
            TO.allocator_reset!(allocator, cp)
        end
    end
    n = prod(ddims)
    return reshape(G, n, n), ddims
end

# `R' * R == G` and `R⁻¹ * R` the projector onto the kept eigenvectors, keeping at most `rank`
# eigenvalues and none below `rtol` times the largest. Solved in 64 bits: cuSOLVER's `heevd` returns
# NaN eigenvectors for some ComplexF32 Gram matrices with finite entries.
function gram_root(G::AbstractMatrix, rank, rtol)
    n, T = size(G, 1), eltype(G)
    Gw = _as_eltype(promote_type(T, Float64), G)
    D, V = eigh_full!((Gw + Gw') / 2)
    λ = diagview(D)
    λh = Array(λ)
    r = min(rank, count(>(rtol * λh[end]), λh))
    kept = (n - r + 1):n
    s = sqrt.(λ[kept])
    Vr = V[:, kept]
    return _as_eltype(T, copy(Vr') .* s), _as_eltype(T, Vr ./ transpose(s))
end

function gram_forward!(
        A, envaxes, matrices, domain, backend, allocator;
        blocklength = GRAM_BLOCKLENGTH, rtol = 10 * eps(real(eltype(A)))
    )
    for k in eachindex(matrices)
        absorb_inplace!(A, envaxes[k], matrices[k], false, blocklength, backend, allocator)
    end
    G, ddims = gram_matrix(A, domain, blocklength, backend, allocator)
    n = size(G, 1)
    R, R⁻¹ = gram_root(G, min(n, length(A) ÷ n), rtol)
    r = size(R, 1)
    return reshape(R, r, ddims...), reshape(R⁻¹, ddims..., r)
end

# A buffer's usable length from its first element, and its first `n` elements as a vector. A GPU
# caller extends both to `CuVector`, whose `maxsize` keeps the capacity of a prefix.
buffer_capacity(x::AbstractVector) = length(x)
buffer_capacity(x::SubArray{<:Any, 1, <:Vector, <:Tuple{UnitRange}}) =
    length(parent(x)) - first(only(parentindices(x))) + 1
buffer_prefix(x::AbstractVector, n) = n == length(x) ? x : view(x, 1:n)
function buffer_prefix(x::SubArray{<:Any, 1, <:Vector, <:Tuple{UnitRange}}, n)
    i = first(only(parentindices(x)))
    return view(parent(x), i:(i + n - 1))
end

_keeps_capacity(own) = buffer_capacity(buffer_prefix(similar(own, 2), 1)) == 2

# Elements of the largest tensor `maxdim` allows, with the environment axes and the bond at `maxdim`.
function gram_capacity(A, envaxes, domain, maxdim)
    isnothing(maxdim) && return 0
    virtual = (envaxes..., last(domain))
    return prod(i -> i in virtual ? max(size(A, i), maxdim) : size(A, i), 1:ndims(A))
end

# `A * R⁻¹ * Rp`, the `domain` axes replaced by those of `Rp`, then the inverse environments absorbed.
# Returns the tensor and the order of `A`'s axes it is stored in.
function gram_backward!(
        own, A, envaxes, domain, R⁻¹, Rp, inv_matrices, backend, allocator;
        blocklength = GRAM_BLOCKLENGTH, capacity = 0
    )
    N, nd, r = ndims(A), length(domain), size(R⁻¹, ndims(R⁻¹))
    X = reshape(
        reshape(R⁻¹, :, r) * reshape(_as_eltype(eltype(A), Rp), r, :),
        size(R⁻¹)[1:nd]..., size(Rp)[2:end]...
    )
    newsize(i) = (p = findfirst(==(i), domain); isnothing(p) ? size(A, i) : size(Rp, 1 + p))
    n = prod(newsize, 1:N)
    fits = n <= buffer_capacity(own)

    # With the bond last, every environment fibre keeps its offsets as the bond changes extent. With
    # an environment axis last, a block along it overlaps only later input blocks when growing.
    reverse_blocks = false
    if n == length(A) || (fits && last(domain) == N)
        order, j, U = ntuple(identity, N), _cut_axis(A, domain), nothing
    elseif fits && !(N in domain)
        order, j, U, reverse_blocks = ntuple(identity, N), N, nothing, n > length(A)
    else
        rest = Tuple(setdiff(1:N, domain))
        order, j = (rest..., domain...), _cut_axis(A, domain)
        buf = similar(own, n > length(A) && _keeps_capacity(own) ? max(n, capacity) : n)
        U = reshape(buffer_prefix(buf, n), map(newsize, order))
    end
    shared = isnothing(U)
    if shared
        U = n == length(A) ? A : reshape(buffer_prefix(own, n), map(newsize, order))
    end

    label(i) = (p = findfirst(==(i), domain); isnothing(p) ? i : 2N + p)
    IA = ntuple(i -> (p = findfirst(==(i), domain); isnothing(p) ? i : N + p), N)
    IX = (ntuple(p -> N + p, nd)..., ntuple(p -> 2N + p, nd)...)
    pA, pX, pAU = TO.contract_indices(IA, IX, map(label, order))

    qj = findfirst(==(j), order)
    perslice = max(length(A), length(U)) ÷ size(A, j)
    ranges = collect(Iterators.partition(axes(A, j), max(1, blocklength ÷ perslice)))
    cp = TO.allocator_checkpoint!(allocator)
    try
        scratch = _scratch_slot(A, allocator, length(selectdim(U, qj, first(ranges))))
        for rg in (reverse_blocks ? reverse(ranges) : ranges)
            u = selectdim(U, qj, rg)
            s = _slot(scratch, size(u))
            _step!(s, selectdim(A, j, rg), pA, X, pX, pAU, backend, allocator)
            TO.tensoradd!(u, s, _identity_perm(u), false, TO.One(), TO.Zero(), backend, allocator)
        end
    finally
        TO.allocator_reset!(allocator, cp)
    end
    if !shared
        free_scratch_buffer!(A)
        free_scratch_buffer!(own)
    end
    for k in eachindex(inv_matrices)
        q = findfirst(==(envaxes[k]), order)
        absorb_inplace!(U, q, inv_matrices[k], true, blocklength, backend, allocator)
    end
    return U, order
end

const DENSE_SVD_KWARGS = (:maxdim, :mindim, :cutoff, :alg)

function truncation_strategy(; maxdim = nothing, mindim = nothing, cutoff = nothing)
    bounds = (
        (isnothing(maxdim) ? () : (truncrank(maxdim),))...,
        (isnothing(cutoff) ? () : (truncerror(; rtol = sqrt(cutoff)),))...,
    )
    isempty(bounds) && return notrunc()
    trunc = reduce(&, bounds)
    return isnothing(mindim) ? trunc : trunc | truncrank(mindim)
end

# A truncated SVD from a Gaussian sketch of `maxdim + oversample` columns refined by `niter` power
# iterations (Halko, Martinsson and Tropp 2011); requires `maxdim`.
struct RandomizedSVD
    oversample::Int
    niter::Int
end
RandomizedSVD(; oversample = 64, niter = 2) = RandomizedSVD(oversample, niter)

function svd_algorithm(alg::AbstractString)
    alg == "divide_and_conquer" && return DivideAndConquer()
    alg == "qr_iteration" && return QRIteration()
    alg == "jacobi_algorithm" && return Jacobi()
    alg == "randomized" && return RandomizedSVD()
    return error(
        "svd_algorithm: no MatrixAlgebraKit counterpart for alg $(repr(alg)). Pass " *
            "\"divide_and_conquer\", \"qr_iteration\", \"jacobi_algorithm\", \"randomized\", " *
            "or a MatrixAlgebraKit algorithm."
    )
end
svd_algorithm(alg) = alg

trunc_svd!(M, alg; maxdim, mindim, cutoff) =
    svd_trunc!(M; trunc = truncation_strategy(; maxdim, mindim, cutoff), alg)

# Falls back to the full SVD when the sketch would span the smaller side of `M`. The weight outside
# the sketch, `norm(M)^2` less the sketched weight, is taken as zero below its rounding error.
function trunc_svd!(M, alg::RandomizedSVD; maxdim, mindim, cutoff)
    m, n = size(M)
    isnothing(maxdim) && throw(ArgumentError("RandomizedSVD requires maxdim"))
    l = min(maxdim + alg.oversample, m, n)
    l == min(m, n) && return trunc_svd!(M, nothing; maxdim, mindim, cutoff)

    total = Float64(norm(M))^2
    Q = first(qr_compact!(M * copyto!(similar(M, n, l), randn(eltype(M), n, l))))
    for _ in 1:alg.niter
        Q = first(qr_compact!(M * first(qr_compact!(M' * Q))))
    end
    W, S, Zᴴ = svd_compact!(M' * Q)
    s = diagview(S)
    w = abs2.(Float64.(Array(s)))
    outside = total - sum(w)
    outside = outside <= 100 * eps(real(eltype(M))) * total ? 0.0 : outside
    tail = reverse(cumsum(reverse(w)))
    r = isnothing(cutoff) ? l :
        something(findfirst(k -> outside + get(tail, k + 1, 0.0) <= cutoff * total, 1:l), l)
    r = min(r, maxdim)
    isnothing(mindim) || (r = max(r, min(mindim, l)))
    U = Q * copy(Zᴴ[1:r, :]')
    Vᴴ = copy(W[:, 1:r]')
    return U, Diagonal(s[1:r]), Vᴴ, real(eltype(M))(sqrt(outside + get(tail, r + 1, 0.0)))
end

function gate_array(o::ITensor, sinds)
    ins = prime.(sinds)
    (!hasqns(o) && ndims(o) == 2 * length(sinds)) || return nothing
    issetequal(inds(o), Index[sinds..., ins...]) || return nothing
    return ITensors.array(o, sinds..., ins...)
end

function gate_split(
        gate::AbstractArray, R1::AbstractArray, R2::AbstractArray;
        maxdim = nothing, mindim = nothing, cutoff = nothing, alg = nothing,
        allocator = TO.DefaultAllocator(), backend = TO.DefaultBackend(), kwargs...
    )
    ns1, ns2 = ndims(R1) - 2, ndims(R2) - 2
    bond = ns1 + ns2 + 1
    @assert size(R1, ndims(R1)) == size(R2, ndims(R2))
    @assert ndims(gate) == 2 * (ns1 + ns2)

    r1labels = (-1, (1:ns1)..., bond)
    r2labels = (-(2 + ns1), ((ns1 + 1):(ns1 + ns2))..., bond)
    gatelabels = (
        (-i for i in 2:(1 + ns1))...,
        (-i for i in (3 + ns1):(2 + ns1 + ns2))...,
        (1:(ns1 + ns2))...,
    )
    tlabels = (-1, (1:ns1)..., -(2 + ns1), ((ns1 + 1):(ns1 + ns2))...)

    TC = TO.promote_contract(TO.scalartype(R1), TO.scalartype(R2), TO.scalartype(gate))
    A1, A2, G = _as_eltype(TC, R1), _as_eltype(TC, R2), _as_eltype(TC, gate)
    q1, q2 = size(R1, 1), size(R2, 1)
    d1, d2 = size(R1)[2:(1 + ns1)], size(R2)[2:(1 + ns2)]
    # A wide matrix's SVD goes through its adjoint, a copy and a larger cuSOLVER workspace (6.1
    # against 4.3 GiB at 5200 x 20800), so M is built with its longer side as rows.
    flip = q1 * prod(d1) < q2 * prod(d2)
    side1, side2 = ntuple(i -> -i, 1 + ns1), ntuple(i -> -(1 + ns1 + i), 1 + ns2)
    outlabels = flip ? (side2..., side1...) : (side1..., side2...)
    rows, cols = flip ? (q2 * prod(d2), q1 * prod(d1)) : (q1 * prod(d1), q2 * prod(d2))

    cp = TO.allocator_checkpoint!(allocator)
    U, S, Vt, discarded = try
        pA, pB, pAB = TO.contract_indices(r1labels, r2labels, tlabels)
        T = TO.tensoralloc_contract(TC, A1, pA, false, A2, pB, false, pAB, Val(true), allocator)
        TO.tensorcontract!(
            T, A1, pA, false, A2, pB, false, pAB, TO.One(), TO.Zero(), backend, allocator
        )
        qA, qB, qAB = TO.contract_indices(tlabels, gatelabels, outlabels)
        M = TO.tensoralloc_contract(TC, T, qA, false, G, qB, false, qAB, Val(true), allocator)
        TO.tensorcontract!(
            M, T, qA, false, G, qB, false, qAB, TO.One(), TO.Zero(), backend, allocator
        )
        trunc_svd!(reshape(M, rows, cols), svd_algorithm(alg); maxdim, mindim, cutoff)
    finally
        TO.allocator_reset!(allocator, cp)
    end

    svals = diagview(S)
    k = length(svals)
    err = iszero(discarded) ? zero(discarded) :
        discarded^2 / (norm(svals)^2 + discarded^2)
    root = Diagonal(sqrt.(svals))
    left, right = U * root, permutedims(root * Vt, (2, 1))
    F1, F2 = flip ? (right, left) : (left, right)

    return reshape(F1, q1, d1..., k), reshape(F2, q2, d2..., k), svals, err
end

function onesite_update!(
        o::ITensor, ψᵥ::ITensor; allocator = TO.DefaultAllocator(), blocklength = GRAM_BLOCKLENGTH
    )
    is = collect(inds(ψᵥ))
    sinds = collect(commoninds(ψᵥ, o))
    (hasqns(ψᵥ) || isempty(sinds)) && return nothing
    gate = gate_array(o, sinds)
    isnothing(gate) && return nothing
    pos = [findfirst(==(s), is) for s in sinds]
    any(isnothing, pos) && return nothing

    N, ns = length(is), length(sinds)
    IA = ntuple(i -> (k = findfirst(==(i), pos); isnothing(k) ? i : N + k), N)
    IB = ntuple(j -> j <= ns ? pos[j] : N + (j - ns), 2ns)
    pA, pB, pAB = TO.contract_indices(IA, IB, ntuple(identity, N))

    own = ITensors.data(ψᵥ)
    A = _slot(own, ntuple(i -> dim(is[i]), N))
    g = _as_eltype(eltype(own), gate)
    backend = TO.DefaultBackend()
    j = _cut_axis(A, Tuple(pos))
    ranges = _cut_ranges(A, j, N == ns ? length(A) : blocklength)
    cp = TO.allocator_checkpoint!(allocator)
    try
        buf = _scratch_slot(own, allocator, length(selectdim(A, j, first(ranges))))
        for r in ranges
            a = selectdim(A, j, r)
            s = _slot(buf, size(a))
            _step!(s, a, pA, g, pB, pAB, backend, allocator)
            TO.tensoradd!(a, s, _identity_perm(a), false, TO.One(), TO.Zero(), backend, allocator)
        end
    finally
        TO.allocator_reset!(allocator, cp)
    end
    return ITensors.itensor(A, is...)
end

function simple_update_dense!(
        tensors, matrices, inv_matrices, middle!;
        normalize_tensors = true, allocator = TO.DefaultAllocator(),
    )
    backend = TO.DefaultBackend()
    owns = ntuple(i -> vec(tensors[i]), 2)
    cp = TO.allocator_checkpoint!(allocator)
    try
        scratches = ntuple(i -> _scratch_slot(owns[i], allocator), 2)
        fwd = ntuple(
            i -> qr_forward!(
                owns[i], scratches[i], tensors[i], ntuple(identity, ndims(tensors[i])),
                matrices[i], backend, allocator
            ), 2
        )
        R1, R2, svals, err = middle!(fwd[1][2], fwd[2][2])
        us = ntuple(
            i -> qr_backward!(
                owns[i], scratches[i], fwd[i][1], (R1, R2)[i], inv_matrices[i], fwd[i][3],
                backend, allocator
            ), 2
        )
        if normalize_tensors
            foreach(u -> rmul!(u, inv(norm(u))), us)
            isnothing(svals) || (svals = normalize(svals))
        end
        return us, svals, err
    finally
        TO.allocator_reset!(allocator, cp)
    end
end

function dense_update_legs(o::ITensor, ψᵥ::ITensor, side_envs)
    sinds = collect(commoninds(ψᵥ, o))
    legs = Index[only(commoninds(e, ψᵥ)) for e in side_envs]
    return legs, sinds
end

# `own` is `ψᵥ`'s own storage, which the chain uses as one of its two slots and overwrites -- the
# caller must have given up every other reference to it.
function dense_update_setup(ψᵥ::ITensor, side_envs, legs, sinds, lb, sqrt_cutoff)
    roots = pseudo_sqrt_inv_sqrt.(side_envs; cutoff = sqrt_cutoff)
    T = eltype(ITensors.data(ψᵥ))
    mats(es) = [
        _as_eltype(T, ITensors.array(es[j], legs[j], prime(legs[j]))) for j in eachindex(legs)
    ]
    is = collect(inds(ψᵥ))
    target = Index[legs..., sinds..., lb]
    return (;
        array = ITensors.array(ψᵥ),
        perm = ntuple(i -> findfirst(==(target[i]), is), length(is)),
        inds = is,
        nlegs = length(legs),
        own = ITensors.data(ψᵥ),
        matrices = mats(first.(roots)),
        inv_matrices = mats(dag.(last.(roots))),
    )
end

gram_axes(setup) = setup.perm[1:setup.nlegs], setup.perm[(setup.nlegs + 1):end]

function check_gate_factorization(f)
    f in (:qr, :gram) ||
        throw(ArgumentError("`gate_factorization` must be `:qr` or `:gram`, got $(repr(f))."))
    return f
end

bond_values(svals, newbond::Index) = ITensors.diag_itensor(svals, newbond, sim(newbond))

const _BOUNDARY_GATE_TAG = 1

# `MPI.Send`/`MPI.Recv!` on a device buffer are issued outside the stream the contraction kernels
# run on. A GPU caller closes that gap with
# `TensorNetworkQuantumSimulator.mpi_device_synchronize!() = CUDA.synchronize()`.
mpi_device_synchronize!() = nothing

function send_factor(a::AbstractArray, is, comm; dest)
    MPI.send(collect(is), comm; dest, tag = _BOUNDARY_GATE_TAG)
    mpi_device_synchronize!()
    MPI.Send(a, comm; dest, tag = _BOUNDARY_GATE_TAG)
    return a
end

function recv_factor(like::AbstractArray, comm; source)
    is = MPI.recv(comm; source, tag = _BOUNDARY_GATE_TAG)
    a = similar(like, dim.(Tuple(is)))
    mpi_device_synchronize!()
    MPI.Recv!(a, comm; source, tag = _BOUNDARY_GATE_TAG)
    mpi_device_synchronize!()
    return a, is
end

# `compute` picks the rank running the gate and the SVD. Both ranks must reach this for the same
# gates in the same order, or the sends deadlock.
function simple_update_dense_boundary(
        o::ITensor, ψᵥ::ITensor;
        envs, lb::Index, compute::Bool, other_rank::Integer, comm::MPI.Comm,
        normalize_tensors = true, sqrt_cutoff = nothing, gate_factorization = :qr,
        allocator = TO.DefaultAllocator(), apply_kwargs...
    )
    gram = check_gate_factorization(gate_factorization) === :gram
    @assert all(ndims(env) == 2 for env in envs)
    all(in(DENSE_SVD_KWARGS), keys(apply_kwargs)) || error(
        "simple_update_dense_boundary: cannot honour apply kwargs " *
            "$(setdiff(keys(apply_kwargs), DENSE_SVD_KWARGS)); this path implements " *
            "$(DENSE_SVD_KWARGS) only.",
    )
    sqrt_cutoff_ref = isempty(envs) ? ψᵥ : first(envs)
    sqrt_cutoff = isnothing(sqrt_cutoff) ? 10 * eps(real(scalartype(sqrt_cutoff_ref))) : sqrt_cutoff

    legs, sinds = dense_update_legs(o, ψᵥ, envs)
    setup = dense_update_setup(ψᵥ, envs, legs, sinds, lb, sqrt_cutoff)
    backend = TO.DefaultBackend()

    cp = TO.allocator_checkpoint!(allocator)
    if gram
        envaxes, domain = gram_axes(setup)
        R, R⁻¹ = gram_forward!(setup.array, envaxes, setup.matrices, domain, backend, allocator)
    else
        scratch = _scratch_slot(setup.own, allocator)
        Q, R, q_in_scratch = qr_forward!(
            setup.own, scratch, setup.array, setup.perm, setup.matrices, backend, allocator
        )
        # A reshaped CuArray holds its own reference to `own`'s buffer, which would otherwise keep it
        # allocated through `qr_backward!`'s `free_scratch_buffer!(own)`.
        free_scratch_buffer!(setup.array)
    end

    if compute
        Rother, isother = recv_factor(R, comm; source = other_rank)
        sother = collect(isother)[2:(end - 1)]
        gate = gate_array(o, Index[sinds...; sother...])
        isnothing(gate) && error(
            "simple_update_dense_boundary: $(o) is not a plain dense operator on the site indices " *
                "$(Index[sinds...; sother...]) and their primes.",
        )
        L, Rr, svals, err = gate_split(gate, R, Rother; allocator, apply_kwargs...)
        newbond = Index(length(svals), "Link,l")
        send_factor(Rr, Index[first(isother); sother...; newbond], comm; dest = other_rank)
        MPI.send((svals, err), comm; dest = other_rank, tag = _BOUNDARY_GATE_TAG)
        Rp = L
    else
        send_factor(R, Index[Index(size(R, 1), "Link,qr"); sinds...; lb], comm; dest = other_rank)
        Rp, isp = recv_factor(R, comm; source = other_rank)
        svals, err = MPI.recv(comm; source = other_rank, tag = _BOUNDARY_GATE_TAG)
        newbond = last(isp)
    end

    u = try
        if gram
            gram_backward!(
                setup.own, setup.array, envaxes, domain, R⁻¹, Rp, setup.inv_matrices,
                backend, allocator;
                capacity = gram_capacity(setup.array, envaxes, domain, get(apply_kwargs, :maxdim, nothing))
            )
        else
            qr_backward!(
                setup.own, scratch, Q, Rp, setup.inv_matrices, q_in_scratch, backend, allocator
            )
        end
    finally
        TO.allocator_reset!(allocator, cp)
    end

    if gram
        u, order = u
        uinds = replace(setup.inds, lb => newbond)[collect(order)]
    else
        uinds = Index[legs..., sinds..., newbond]
    end
    if normalize_tensors
        rmul!(u, inv(norm(u)))
        svals = normalize(svals)
    end
    return ITensors.itensor(u, uinds...), bond_values(svals, newbond), err
end

function simple_update_dense(
        o::ITensor, ψ⃗::Vector{<:ITensor};
        envs, normalize_tensors = true, sqrt_cutoff = nothing, gate_factorization = :qr,
        allocator = TO.DefaultAllocator(), apply_kwargs...
    )
    gram = check_gate_factorization(gate_factorization) === :gram
    fallback() = simple_update(o, ψ⃗; envs, normalize_tensors, sqrt_cutoff, apply_kwargs...)

    length(ψ⃗) == 2 || return fallback()
    any(hasqns, ψ⃗) && return fallback()
    all(in(DENSE_SVD_KWARGS), keys(apply_kwargs)) || return fallback()

    sqrt_cutoff_ref = isempty(envs) ? first(ψ⃗) : first(envs)
    sqrt_cutoff = isnothing(sqrt_cutoff) ? 10 * eps(real(scalartype(sqrt_cutoff_ref))) : sqrt_cutoff

    lb = only(commoninds(ψ⃗[1], ψ⃗[2]))
    side_envs = ntuple(i -> filter(env -> hascommoninds(env, ψ⃗[i]), envs), 2)
    @assert all(ndims(env) == 2 for env in vcat(side_envs...))
    sides = ntuple(i -> dense_update_legs(o, ψ⃗[i], side_envs[i]), 2)
    legs, sinds = first.(sides), last.(sides)

    all(i -> !isempty(legs[i]), 1:2) || return fallback()
    gate = gate_array(o, Index[sinds[1]...; sinds[2]...])
    isnothing(gate) && return fallback()

    setups = ntuple(
        i -> dense_update_setup(ψ⃗[i], side_envs[i], legs[i], sinds[i], lb, sqrt_cutoff), 2
    )
    fill!(ψ⃗, ITensor())
    backend = TO.DefaultBackend()
    gram && return simple_update_dense_gram(setups, gate, lb, normalize_tensors, allocator; apply_kwargs...)

    cp = TO.allocator_checkpoint!(allocator)
    try
        scratches = ntuple(i -> _scratch_slot(setups[i].own, allocator), 2)
        fwd = ntuple(
            i -> qr_forward!(
                setups[i].own, scratches[i], setups[i].array, setups[i].perm,
                setups[i].matrices, backend, allocator
            ), 2
        )
        # A reshaped CuArray holds its own reference to `own`'s buffer, which would otherwise keep it
        # allocated through `qr_backward!`'s `free_scratch_buffer!(own)`.
        foreach(s -> free_scratch_buffer!(s.array), setups)
        R1, R2, svals, err = gate_split(gate, fwd[1][2], fwd[2][2]; allocator, apply_kwargs...)
        us = ntuple(
            i -> qr_backward!(
                setups[i].own, scratches[i], fwd[i][1], (R1, R2)[i],
                setups[i].inv_matrices, fwd[i][3], backend, allocator
            ), 2
        )
        if normalize_tensors
            foreach(u -> rmul!(u, inv(norm(u))), us)
            isnothing(svals) || (svals = normalize(svals))
        end
        newbond = Index(length(svals), "Link,l")
        updated_tensors = ITensor[
            ITensors.itensor(us[1], legs[1]..., sinds[1]..., newbond),
            ITensors.itensor(us[2], legs[2]..., sinds[2]..., newbond),
        ]
        return updated_tensors, bond_values(svals, newbond), err
    finally
        TO.allocator_reset!(allocator, cp)
    end
end

function simple_update_dense_gram(setups, gate, lb, normalize_tensors, allocator; apply_kwargs...)
    backend = TO.DefaultBackend()
    ax = map(gram_axes, setups)
    fwd = ntuple(
        i -> gram_forward!(
            setups[i].array, ax[i][1], setups[i].matrices, ax[i][2], backend, allocator
        ), 2
    )
    R1, R2, svals, err = gate_split(gate, fwd[1][1], fwd[2][1]; allocator, apply_kwargs...)
    maxdim = get(apply_kwargs, :maxdim, nothing)
    back = ntuple(
        i -> gram_backward!(
            setups[i].own, setups[i].array, ax[i]..., fwd[i][2], (R1, R2)[i],
            setups[i].inv_matrices, backend, allocator;
            capacity = gram_capacity(setups[i].array, ax[i]..., maxdim)
        ), 2
    )
    us = first.(back)
    if normalize_tensors
        foreach(u -> rmul!(u, inv(norm(u))), us)
        svals = normalize(svals)
    end
    newbond = Index(length(svals), "Link,l")
    updated_tensors = ITensor[
        ITensors.itensor(us[i], replace(setups[i].inds, lb => newbond)[collect(back[i][2])]...)
            for i in 1:2
    ]
    return updated_tensors, bond_values(svals, newbond), err
end
