# Four shared sums in the AG skip encoder

The AArch64 prover uses one [generated encoder](../crates/flock-core/src/genus95_curve_code/slp_pair.rs).
Pairing the inputs and outputs saves 155 XORs per operand. Sharing four sums saves another 49.
The circuit depth increases from 13 to 14. The extension matrix, product message, proof format and verifier stay unchanged.

To review the change, start with the [circuit counts](#circuit-construction-and-xor-counts)
and [equivalence checks](#regeneration-and-equivalence). The
[test generator](../crates/flock-core/src/genus95_curve_code/encoder_gen.rs)
reconstructs the original circuit, the pairing control and the deployed circuit from the same matrix.

## What the encoder computes

In [Speeding up Sumcheck using Algebraic Geometry](https://eprint.iacr.org/2026/2494),
Dalal, Bünz, Hemo and Rothblum write the product of two messages as $B(Ra,Rb)$ (Theorem 4.1).
For binary operands $a,b$, Flock represents $B(Ra,Rb)$ as a 222-bit `ProductMessage`.
The prover's `Round1Message` carries 158 product coordinates and 64 folded coordinates of $c$, all in $\mathbb F_{2^{128}}$.
The encoder changes only the computation of $R$ on each operand.
The paired circuit uses 1,601 two-input XOR gates per operand in the generated source, down from 1,805.
The rank calculation below determines how many independent sums suffice for one part of this computation.
The choice of basis and the synthesis algorithm determine the gate count.

In the genus-95 instance of Appendix A, each operand gives the values of an interpolating function at the 64 rational points of the curve over $\mathbb F_2$.
Flock numbers bits from zero. Bit $i$ gives the value at $P_{i+1}$ in the one-based ordering of (A.3).
These values determine the function uniquely by (A.5).
Remark 1.3 and footnote 3 identify the cost of the matrix-vector multiplication.
Flock already shares XORs across rows of $R$ using Paar's algorithm.

We first investigated a recursive split along the three double covers.
That construction required the symmetry to preserve the interpolation divisor class, a condition that fails here.
The symmetry still pairs the input points. In Flock's matrix we found that four independent sums determine
all 79 differences between paired local coefficients when inputs agree within pairs.
The paired encoder combines those sums with a correction for arbitrary inputs.

The matrix calculation and the correction formula suffice to verify the encoder.
The quotient curve gives a lower bound on the dimension of the space of fixed functions.
A calculation in Flock's interpolation basis identifies their evaluations with the kernel of the restricted difference map and proves equality.
Run the matrix and numerator checks in `genus95_curve_code/tests.rs` from the workspace root.

```sh
cargo test --locked -p flock-core --lib paired_jet_differences_have_rank_four
```

## Point pairing under the involution

Appendix A.2 writes $R$ as 64 identity rows followed by a $158 \times 64$ block $R_0$.
Write $M=R_0$. Its rows give the additional coefficients of the local expansions, grouped by order.
The entire $222 \times 64$ matrix is `R_ROWS` in `sage_data.rs`.
Flock pads the 158 new rows with two zeros in `derived_m()`.
Orders one and two each use all 64 points. Order three uses the first 30 points by (A.4).
We refer to these local expansion coordinates as jet coordinates.

The curve $X$ is an eightfold Artin–Schreier cover. Each rational point of the base curve splits into eight points.
Equation (A.3) labels them by three bits $(z_1,z_2,z_3)$.
Adding one to $z_2$ and $z_3$ preserves the equations $z_i^2+z_i=g_i(x,y)$.
This involution $\sigma$ XORs the label with `011`.
The import permutation mentioned in `sage_data.rs` is the identity for this ordering.
Here $\sigma$ always denotes the curve involution.

In the fourth fiber the labels have order `000 001 010 011 101 110 100 111`.
The two labels without third-order coefficients in this fiber are `100` and `111`.
Their XOR is `011`, the only nonzero translation that exchanges them.
The other fibers use ordinary binary order and have either eight or zero third-order coefficients.
Thus $\sigma$ preserves the point set for each order and groups the 158 coefficient slots into $32+32+15=79$ pairs of equal order.
How the coefficients themselves transform under pullback depends on the local coordinates.

Apply `011` to the labels in (A.3) before converting back to Flock's zero-based indices.
For instance, index 28 has label `101` and pairs with index 29, whose label is `110`.
Applying the XOR directly to index 28 would give 31.

All pairs are within one operand. A bit position in a SIMD plane indexes a separate message.

## The divisor class required for the recursive split

In an Artin–Schreier double cover, write a function as $a+bz$ with $a,b$ on the curve below.
At a split rational point where $z$ has values zero and one, the two lifts give $a$ and $a+b$.
Their difference recovers $b$ with one XOR.
The recursive approach we considered would repeat this split while reusing the interpolation divisor class.
Pullback sends $\mathcal L(D)$ to $\mathcal L(\sigma^*D)$, so reuse of this class would require $\sigma^*D\sim D$.
For the divisor $D=16Q_{10}+A_8-B_{10}$ in Appendix A, $\sigma^*D$ is not linearly equivalent to $D$.

<details>
<summary>The degree bound for a principal divisor difference</summary>

The curve $X$ has genus 95 and 64 rational points.
The deck transformation fixes the unique point $Q_{10}$ over its base point.
It moves both split points $A_8$ and $B_{10}$, even as closed points.
Exponentiation in the residue fields specified after (A.4) gives $x_A^{16}\ne x_A$, $x_B^4\ne x_B$ and $y_B^{32}\ne y_B$.
For $A_8$ the only maximal proper subfield has degree four. For $B_{10}$ the maximal proper subfields have degrees two and five.
These inequalities exclude each such subfield for the corresponding coordinate pair $(x,y)$.
The two pairs have Frobenius orbits of lengths eight and ten, the full degrees of the respective points.
Thus a Frobenius power fixing $x,y$ also fixes the three labels, whereas $\sigma$ changes two of them.
The divisor $\sigma^*D-D$ has positive and negative parts of degree 18 each.
If it were principal, its function would give a map of degree 18 to the projective line over $\mathbb F_2$.
The target has only three rational points, so the three fibers above them could hold at most $3\cdot18=54$ of the 64 rational points.
This contradiction rules out preservation of the divisor class.

</details>

We call $f\in\mathcal L_X(D)$ fixed if $f=\sigma^*f$ in the function field $\mathbb F_2(X)$.
This comparison does not require $\sigma^*$ to preserve $\mathcal L_X(D)$.
Every fixed function takes equal values within each pair, which motivates restricting the encoder to these inputs.

## Finding the four sums in the matrix

Work over $\mathbb F_2$ with indices starting at zero.
Within each pair put the smaller index first, then sort the pairs by their first index.
For outputs, take the jet orders in turn, using the same pair order within each.
Let $I$ duplicate each of 32 values into both positions of its pair.
Let $L$ XOR the two outputs of each pair.
If $u$ contains the 32 common values, the vector of 79 differences is $Cu$ with

$$
C=LMI\in\mathbb F_2^{79\times32}.
$$

Every row of $M$ has even weight, so the all-ones input lies in the kernel of $C$ for any pairing.
The pairing from $\sigma$ yields a kernel of dimension 28, as the following calculation shows.

Each entry of $C$ is the parity of a two-by-two block of $M$.
For output pair $(i,j)$ and input pair $(a,b)$ this is

$$
M_{ia}+M_{ib}+M_{ja}+M_{jb}.
$$

XOR the paired rows, then XOR the paired columns.
Bit $k$ of the resulting mask selects input pair $k$.
The first four rows of $C$ have the following hexadecimal masks.

| First-order indices | Mask |
|---|---|
| 0 and 3 | `7fc21cb9` |
| 1 and 2 | `555a6aa5` |
| 4 and 7 | `3cc3cccc` |
| 5 and 6 | `aaa5955a` |

Let $H$ be the $4\times32$ matrix of these rows.
The test enumerates the 16 subset sums of these rows.
All are distinct, so the rows are independent.
The set of distinct rows of $C$ equals this set of sums.
Hence $\operatorname{rank}C=4$ and $C=WH$.
Each of the 79 rows of $W\in\mathbb F_2^{79\times4}$ selects the unique subset for that difference.

### Reuse of the four sums

Each entry of $Hu$ is the XOR of the input values selected by one of the four masks above.
In the order of the four masks, the column weights of $W$ are **38, 35, 39 and 35**.
These are the numbers of difference formulas in which each sum occurs before Paar synthesis.
For example, the first-order differences at pairs $(0,3)$, $(13,14)$ and $(56,59)$
all select just the first sum, with mask `7fc21cb9`.
The synthesized circuit can share intermediate XORs across these formulas.

Since $C$ has 32 columns and rank four, its kernel has dimension $32-4=28$.
This kernel consists of the pair values for which the local coefficients agree within every pair.
The function calculation below identifies this kernel with the vectors of common values of fixed interpolants.

## Extending the calculation to unequal pairs

On arbitrary inputs the 79 differences have rank 36, as the test checks by binary elimination on $LM$.
Collect the first members of the input pairs in $u$ and the second members in $v$.
Compute $s=u+v$.
Let $J$ place its argument in the second position of each pair and zero in the first.
For the operand $x$ in its original order, the decomposition $(u,v)=(u,u)+(0,s)$ in pair order gives $x=Iu+Js$.
By linearity, the differences satisfy

$$
d=LMx=\underbrace{W(Hu)}_{\text{shared part}}+\underbrace{(LMJ)s}_{\text{correction}}.
$$

At fixed $s$, varying $u$ changes the differences through the four rows of $H$.
For the three pairs above the shared part is identical, while the masks applied to $s$ are distinct.
The change of variables $x\leftrightarrow(u,s)$ is invertible. Hence the correction map $LMJ$ has rank 32, since

$$
36=\operatorname{rank}[C\;\;LMJ]\le 4+\operatorname{rank}(LMJ)\le 4+32.
$$

Let $P$ select the first output of every pair.
Write $r$ for these representatives. Only the lower left block uses the factorization.

$$
\begin{pmatrix} r \\ d\end{pmatrix} =
\begin{pmatrix} PMI & PMJ \\ WH & LMJ\end{pmatrix}
\begin{pmatrix} u \\ s\end{pmatrix}.
$$

Compute $Hu$ once per operand and synthesize $r$ and $d$ together.
Write $r$ to the first positions and $r+d$ to the second positions.
This recovers $Mx$ in its original order. The representative rows still use both $u$ and $s$.
Any linear factorization of $C$ through $k$ intermediate sums requires $k\ge4$, since $C$ has rank four.
Thus $C=WH$ has minimum intermediate dimension for the restricted difference map.
The rank argument gives no minimum XOR count for the complete encoder.

### Cancellation in the first-order pair at indices 9 and 10

A mask acts by taking the parity of its intersection with the input bits.
For this pair, the difference is the XOR of `96665996` applied to $u$ and `aa10e49e` applied to $s$.
The first mask is the XOR of rows 2 and 3 of $H$ with indices starting at zero.
The second takes just the columns for the second members of the input pairs.
Set only input 1, the first member of pair $(1,2)$.
Then only bit 1 is set in each of $u$ and $s$.
Each term gives one, so the actual difference is zero.
Omitting the correction would give one.

## Dimension of the kernel

The rank first appeared in Flock's matrix. The quotient curve gives a geometric explanation of the large kernel.

### The geometric bound

Let $Z=X/\langle\sigma\rangle$ be the quotient of the genus-95 curve $X$ by the involution.
Pullback identifies $\mathbb F_2(Z)$ with the fixed subfield of $\mathbb F_2(X)$.
The fixed interpolants therefore form the intersection $\mathcal L_X(D)\cap\mathbb F_2(Z)$.
The quotient has genus 43.

<details>
<summary>Computing the genus by Riemann–Hurwitz</summary>

The original cover has degree eight over a base curve of genus four.
Riemann–Hurwitz gives the degree of the different as $188-8\cdot6=140$.
The cover is Galois. All points over a given base point have the same ramification index.
Appendix A identifies $Q_{10}$ as the only ramified point over its image, so it is the only point above it.
Both $Q_{10}$ and its image have degree ten, so the residue degree is one and the ramification index is eight.
The inertia group has order eight. In characteristic two it coincides with wild inertia.
The lower ramification groups $G_0$ and $G_1$ therefore both have order eight.
Their contributions $10(7+7)=140$ exhaust the different. All higher groups are trivial and no other point ramifies.
Intersecting the lower groups with $\langle\sigma\rangle$ gives a different of degree $10(1+1)=20$ for $X\to Z$.
Thus $188=2(2g_Z-2)+20$ gives $g_Z=43$.

</details>

For each point of $Z$, divide the coefficients of $D$ at the points above it by the corresponding ramification indices.
Round down and take the minimum. This defines a divisor $D_{\downarrow}$ on $Z$.
Pullback multiplies valuations by the ramification index, so these are exactly the constraints on a fixed function.
Thus pullback identifies $\mathcal L_Z(D_{\downarrow})$ with $\mathcal L_X(D)\cap\mathbb F_2(Z)$.
At $Q_{10}$ the ramification index is two. The two-element orbits of $A_8$ and $B_{10}$ are split above their images.
The three coefficients on $Z$ are $16/2=8$, $\min(1,0)=0$ and $\min(-1,0)=-1$.
The images of $Q_{10}$ and $B_{10}$ both have degree ten, giving $\deg D_{\downarrow}=8\cdot10-10=70$.
Riemann–Roch gives the lower bound

$$
\dim\mathcal L_Z(D_{\downarrow})\ge 70+1-43=28.
$$

Evaluation at the 64 input points is an isomorphism by (A.5).
Suppose the local parameters and scalings at paired points correspond under $\sigma$.
Fixed functions then have equal coefficients at paired points, so their vectors of 32 common values lie in $\ker C$.
Under this hypothesis $\dim\ker C\ge28$ and $\operatorname{rank}C\le32-28=4$.

Under the same compatibility condition the converse follows from the number of zeros.
If the values and the first two coefficients agree at every pair, the difference $f+\sigma^*f$ for $f\in\mathcal L_X(D)$
vanishes to order at least three at all 64 points. Its poles are bounded by
$\max(D,\sigma^*D)=16Q_{10}+A_8+\sigma^*A_8$, of degree $16\cdot10+2\cdot8=176$.
Since $3\cdot64=192>176$, this difference must vanish identically.
The next calculation checks the equivalence in the actual coordinates without assuming compatibility.

### Checking the kernel in Flock's coordinates

Let $f$ interpolate $Iu$ in the [published basis](https://github.com/succinctlabs/AG-skip-Verification-Certificate/blob/84f045a08292b4a3dadc0cbf257f391fe9641fc5/F2_human_audit/F2_genus95_candidate_base_evaluator_polynomials.sage#L1-L14).
The certificate uses an effective representative $D+\operatorname{div}(t)$.
Division by $t$ preserves input values and the property of being fixed, as verified below.
A multiplier taking the value one at each input point can still change higher local coefficients.
We therefore compare the kernels directly.

The common denominator of $f$ and $\sigma^*f$ depends only on $x$.
It cancels when testing equality in the function field. This calculation uses no substitution at places where the denominator vanishes.
Write $Uu$ for the vector of numerator coefficients of $f+\sigma^*f$ over this denominator.
In the numerator of $f$, the coefficient of each of $1$ and $z_1$ has the form

$$
a+bz_3+cz_2+dz_2z_3.
$$

Replacing $z_2,z_3$ by $z_2+1,z_3+1$ and adding the original expression gives $b+c+d+d(z_2+z_3)$.
Here $a,b,c,d$ are polynomials in $x,y$ with $y$-degree below four.
By (B.2) and the basis argument in Appendix B.1, the 32 monomials $y^jz_1^{e_1}z_2^{e_2}z_3^{e_3}$ with $0\le j<4$ and $e_i\in\{0,1\}$ are independent over $\mathbb F_2(x)$.
Thus $f+\sigma^*f$ vanishes exactly when all its numerator coefficients vanish.

The test reads `BASE_GAMMA_SLOT_MASKS` in the order used by `evaluator.rs`.
It forms the masks for $b+c+d$ and $d$ and restricts each mask to paired inputs.
The distinct rows of $U$ are exactly the same 16 masks as those of $C$.
Their row spaces therefore coincide, which proves

$$
\ker U=\ker C,\qquad \dim\ker C=28.
$$

Equal ranks alone would allow different kernels. For the unique interpolant $f$ of $Iu$ the row-space equality gives

$$
Cu=0 \quad\Longleftrightarrow\quad Uu=0
\quad\Longleftrightarrow\quad f=\sigma^*f.
$$

Every fixed interpolant takes equal values within pairs, so the geometric lower bound of 28 is exact.
This rules out invariance of the interpolation space under pullback.
If pullback preserved that space, evaluation would identify its fixed subspace with the entire 32-dimensional space of inputs that agree within pairs.

<details>
<summary>Invariance under the change to the effective divisor</summary>

The [certificate](https://github.com/succinctlabs/AG-skip-Verification-Certificate/blob/84f045a08292b4a3dadc0cbf257f391fe9641fc5/F2_human_audit/R_matrix_F2_genus95_candidate.sage#L4-L9)
uses $D+\operatorname{div}(t)$, where $t$ takes the value one at all input points.
By (A.5) these values determine $t$ uniquely in $\mathcal L(D)$.
An explicit expression verifies that $t$ comes from the base curve.

Let $F$ be the monic quartic in $y$ from Appendix A.1 and put $q=x^5+x^2+1$.
Use $t=N/q^2$ with

$$
\begin{aligned}
N={}&(x^3+x)y^3+(x^3+x^2+x)y^2\\
 &+(x^8+x^7+x^4+x^2+x)y+x^{10}+x^8+x^6+x^3+1.
\end{aligned}
$$

Above $q$ the base curve has the two places below $Q_{10}$ and $B_{10}$.
Each has residue degree two over $q$.
Modulo $q$ the two factors of $F$ have the form $y^2+(x^4+x^2+1)y+r$.
The place below $Q_{10}$ has $r=x^2+x$ and the one below $B_{10}$ has $r=x^4+x^3+1$.
The first gives remainder $(x^4+x^3)y+x^2+1$ for $N$.
Direct elimination gives

$$
\operatorname{Res}_y(F,N)=q^6(x^{10}+x^9+x^6+x^4+1).
$$

The first place contributes zero to the valuation of this norm.
The second has residue degree two, so the valuation of $N$ there is $6/2=3$.
Since $q$ has order one at both places, $t$ has order $-2$ at the first and $1$ at the second.
Pullback gives pole order 16 at $Q_{10}$ and a zero at $B_{10}$.

At finite rational points with $x=0$, substitution gives $t=1$. If $x=1$, the quartic forces $y=0$ and again $t=1$.
At infinity $y$ has pole order seven and $x$ has pole order four by the quartic.
The leading term of both numerator and denominator is $x^{10}$.
Hence $t$ is regular there with value one, and there are no other poles.
Thus $t\in\mathcal L_X(D)$ and $\sigma^*t=t$ because $\sigma$ fixes $x,y$.
Division by $t$ identifies $\mathcal L_X(D)$ with $\mathcal L_X(D+\operatorname{div}(t))$ and carries fixed functions bijectively to fixed functions.

</details>

## Circuit construction and XOR counts

The original encoder used Paar's greedy algorithm on the rows of $M$.
The paired generator in `encoder_gen.rs` calls the same pass on $H$ and then on the representatives and differences together.
Including the correction in the joint pass lets Paar share partial sums across both kinds of outputs.
Both generators read `R_ROWS[64..]` and emit the 158 output rows followed by two zeros.
At each step the pass selects the wire pair that occurs together in the most rows.
It breaks ties by the lexicographic order of local wire numbers.
When no pair occurs twice, each row combines its remaining wires in increasing order from left to right.

We count two-input XOR gates in the generated circuit before compiler optimization.
Depth counts the gates on the longest path.
One NEON call processes 128 messages for one operand in parallel, with one message per bit position.
The product uses a separate encoding for each operand.

| Circuit for one operand | Form $s$ | Sums $Hu$ | Joint synthesis | Recovery | Total XORs | Depth |
|---|---:|---:|---:|---:|---:|---:|
| Original coordinates | 0 | 0 | 1,805 | 0 | 1,805 | 13 |
| Pairing control | 32 | 0 | 1,539 | 79 | 1,650 | 14 |
| Paired with $Hu$ | 32 | 34 | 1,456 | 79 | 1,601 | 14 |

The last two circuits use the same input coordinates, representatives and reconstruction.
The control passes the difference rows directly to joint synthesis.
The paired generator clears the low 32 bits of each difference mask and selects the precomputed sums with bits 64 through 67.
It preserves bits 32 through 63 for the correction and leaves all representative masks unchanged.

The pairing and change of coordinates save 155 gates.
Computing $Hu$ costs 34 gates and removes 83 from joint synthesis, saving **49 more**.
Together these changes save 204 gates (11.3%) under this synthesis rule.
To isolate the effect of $Hu$ on execution time, compare the 1,601-gate circuit with the 1,650-gate control.
The comparison with the original 1,805-gate circuit measures both changes together.

### Basis choice and executable code

The first four rows give an ordered basis directly from $C$. This avoids a basis search and uses the same tie rule as the original generator.
For any invertible $4\times4$ binary matrix $S$, replacing $H$ by $SH$ and $W$ by $WS^{-1}$ preserves $C=WH$.
Paar operates on the resulting row masks, so the same factorization width can give different gate counts.

For example, replace the third basis row by its sum with the second, and recompute the subset selectors.
The new mask `6999a669` already occurs at zero-based row 16 of $C$.
The joint pass then costs 1,449 gates, seven fewer, giving **1,594** gates in total.
A separate pass can replace each repeated 64-bit linear form with its first available wire, including an input wire.
This removes four more gates, giving **1,590** at the same depth of 14.
The same simplification on the original four-row basis would give 1,597.
For instance, `s108` and `s152` in `slp_pair.rs` both XOR inputs 12 and 30.

In one instrumented Linux AArch64 build
(Rust 1.100.1, Neoverse N2, `-C target-cpu=native`), four source circuits gave **three distinct encoder functions**.
The 1,594 and 1,590 symbols identified the same 12,928 bytes at the same address.
Their timing difference cannot measure the effect of eliminating those four gates.
The 1,601 function occupied 12,880 bytes. These are properties of that executable.
The 1,597 simplification was not a timed variant.

The alternative basis did not consistently reduce both encoder replay and padded first-round time relative to 1,601
across the two measured input sizes. The implementation keeps the first four rows and omits the extra simplification pass.
The two smaller timed sources are experimental controls outside this repository.
The AArch64 kernel uses the 1,601-gate encoder in `slp_pair.rs`.

### Regeneration and equivalence

For each of the three circuits in the table, the test-only generator checks all 64 basis inputs in parallel by propagating wire masks through the gates.
The results must equal the 158 rows of $M$ in order followed by two zeros.
Linearity extends this check to every input.
The tests also check each circuit's XOR count and depth.

Run these checks from the workspace root **before regenerating any source**.
`generated_encoder_matches_source` reads the checked-in file at test time and requires byte-for-byte equality, including LF line endings.
The checks run on any architecture.

```sh
cargo test --locked --release -p flock-core --lib -- \
  encoder_gen:: paired_jet_differences_have_rank_four
```

To regenerate the production file, run the following in a clean checkout.
If the file is missing, run the generator on a non-AArch64 host where the kernel is excluded from the build.

```sh
unset AG_PAIR_CONTROL
cargo test --locked --release -p flock-core --lib _generate_straight_line_program_paired -- --ignored --nocapture
git diff --exit-code -- crates/flock-core/src/genus95_curve_code/slp_pair.rs
```

Generate the two controls at fresh paths outside the source tree.
Each command refuses to overwrite an existing control file.

```sh
work=$(mktemp -d)
AG_BASE_CONTROL="$work/original-1805.rs" cargo test --locked --release -p flock-core --lib \
  _generate_straight_line_program_derived -- --ignored --nocapture
AG_PAIR_CONTROL="$work/paired-1650.rs" cargo test --locked --release -p flock-core --lib \
  _generate_straight_line_program_paired -- --ignored --nocapture
```

## AArch64 kernel

The generated code has no runtime permutation or matrix lookup.
The two padding slots are zero just after encoding. The local product can write nonzero values there,
so only its first 158 output slots contribute to the higher-order product coordinates.

### Native checks on AArch64

Run the encoder and AG skip tests on an AArch64 host with NEON and PMULL support.
The existing round-one fold uses PMULL.
The test `encoded_products_match_every_basis_pair` packs the 64 unit vectors into each half of the input planes.
It compares both halves of all 160 encoded planes with `derived_m()`.
For all 4,096 basis pairs it compares the low half of the first 158 product planes from `product_bs` with `product_code_message`.
Separate tests cover the fused product and fold.
Arm CI also proves and verifies BLAKE3 and SHA-256 batches, including a partially filled BLAKE3 batch.

```sh
cargo test --locked --release -p flock-core --lib -- genus95_curve_code:: zerocheck::ag_skip::
cargo test --locked --release -p flock-prover --lib -- --ignored \
  prove_fast_union_ag_roundtrip prove_fast_union_ag_partial_utilization_roundtrip
```

### Measuring the encoder in context

The standalone `ag_breakdown` benchmark times a padded round-one kernel with 92 of 128 columns live, including the product and fold.
A BLAKE3 Fast proof uses `prove_round1_banks_padded` in `zerocheck/ag_skip.rs` for its padded first round.
For a comparison, use a disposable checkout and replace only `slp_pair.rs` with one of the
generated controls above. The source equality test will fail while a control occupies that path.
Run the same benchmarks for each build on the same AArch64 host.

```sh
RAYON_NUM_THREADS=10 cargo bench --locked -p flock-prover --bench ag_breakdown -- 30 5
```

To inspect the first round inside a Fast proof, run the BLAKE3 benchmark.
The `[ag-zc-timing]` line includes the round-one message, C opening and coverage counts.
The full prove call also includes witness generation, commitment, later rounds and opening.
The benchmark verifies a separate proof on the warm-up input and prints its digest.
It uses a different deterministic input for each timed run. Match run indices across builds.

```sh
unset FLOCK_NO_GRIND BLAKE3_NS BLAKE3_FULL_HEIGHT BLAKE3_ZERO_LINEAR BLAKE3_ZERO_INPUTS
export RAYON_NUM_THREADS=2 BLAKE3_PROFILE=fast BLAKE3_ZC=ag BLAKE3_LOG2S=16 BLAKE3_RUNS=3
FLOCK_ZC_TIMING=1 cargo bench --locked -p flock-prover --bench blake3_proof
```

Check that the proof digests agree. For end-to-end comparisons, turn off phase logging,
alternate the build order and compare the same input in each pair. Keep the individual
times instead of comparing the two best runs. Record the CPU, thread count, compiler
flags and any changes to memory preallocation.

The paired program trades fewer source XORs for one extra level of dependencies.
Register pressure and instruction scheduling vary by target. Check the padded round and full
proof time separately, including small batches.
