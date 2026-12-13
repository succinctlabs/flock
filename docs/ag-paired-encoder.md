# Four shared sums in the AG skip encoder

In [Speeding up Sumcheck using Algebraic Geometry](https://eprint.iacr.org/2026/2494),
Dalal, Bünz, Hemo and Rothblum write the product of two messages as $B(Ra,Rb)$ (Theorem 4.1).
In the genus-95 instance of Appendix A, the input points are the 64 rational points of the curve over $\mathbb F_2$.
Flock numbers bits from zero. Bit $i$ gives the value of the interpolating function at $P_{i+1}$ in the one-based ordering of (A.3).
These values determine the function uniquely by (A.5). The product message has 222 bits.
Remark 1.3 and footnote 3 identify a matrix-vector multiplication in this step.
Flock already shares XORs across rows of $R$ using Paar's algorithm.
Can the geometry that defines $R$ expose more sharing before we run Paar?

Before developing the paired encoder, we investigated a recursive split along the three double covers.
It required the symmetry to preserve the interpolation divisor class. That condition fails here.
The encoder uses a weaker property. When paired points have equal values, four independent sums determine all 79 differences between paired coefficients.

The matrix calculation and the correction formula below suffice to check the encoder.
The second part of this note derives a geometric bound and checks the kernel directly in Flock's interpolation basis.
Run the following test in `genus95_curve_code/tests.rs` from the workspace root.

```sh
cargo test --locked -p flock-core --lib paired_jet_differences_have_rank_four
```

## Which points pair up?

Appendix A.2 writes $R$ as 64 identity rows followed by a $158 \times 64$ block $R_0$.
Write $M=R_0$. Its rows give the extra local expansion coefficients, also called jets.
The entire $222 \times 64$ matrix is `R_ROWS` in `sage_data.rs`.
Flock pads the 158 new rows with two zeros in `derived_m()`.
Orders one and two each use all 64 points. Order three uses the first 30 points by (A.4).

The curve is an eightfold Artin–Schreier cover. Each rational point of the base curve splits into eight points.
Equation (A.3) labels them by three bits $(z_1,z_2,z_3)$.
Adding one to $z_2$ and $z_3$ preserves the equations $z_i^2+z_i=g_i(x,y)$.
This involution $\sigma$ XORs the label with `011`.

In the fourth fiber the labels have order `000 001 010 011 101 110 100 111`.
The two labels without third-order jets in this fiber are `100` and `111`.
Their XOR is `011`. This is the only nonzero translation that exchanges them.
The other fibers use the ordinary binary order and have either eight or zero third-order jets.
Thus `011` preserves all three sets of points. This gives 32 input pairs and $32+32+15=79$ output pairs.

All pairs are within one operand. A bit position in a SIMD plane indexes a separate message.

## Why the earlier recursive approach stopped

In an Artin–Schreier double cover, write a function as $a+bz$ with $a,b$ on the curve below.
At a split rational point the two lifts with $z=0$ and $z=1$ give $a$ and $a+b$.
Their difference recovers $b$ with one XOR.
Flock starts with point values and needs to recover local coefficients.
The earlier approach would repeat the split in the same divisor class.
Pullback sends $\mathcal L(D)$ to $\mathcal L(\sigma^*D)$, so this would require $\sigma^*D\sim D$.
For the divisor $D=16Q_{10}+A_8-B_{10}$ in Appendix A, $\sigma^*D$ is not linearly equivalent to $D$.

<details>
<summary>Why preserving this class would imply at most 54 rational points</summary>

The cover has genus 95 and 64 rational points.
The deck transformation fixes the unique point $Q_{10}$ over its base point.
It moves both split points $A_8$ and $B_{10}$, even as closed points.
Using the residue fields after (A.4), one finds $x_A^{16}\ne x_A$, $x_B^4\ne x_B$ and $y_B^{32}\ne y_B$.
For $A_8$ the only maximal proper subfield has degree four. For $B_{10}$ the maximal proper subfields have degrees two and five.
The tests exclude each of these subfields for the corresponding coordinate pair.
Their Frobenius orbits have lengths eight and ten, the full degrees of the points.
Thus a conjugate fixing $x,y$ also fixes the three labels, whereas $\sigma$ changes two of them.
The divisor $\sigma^*D-D$ has positive and negative parts of degree 18 each.
If it were principal, its function would give a map of degree 18 to the projective line over $\mathbb F_2$.
The target has only three rational points, so the three fibers above them could hold at most $3\cdot18=54$ of the 64 rational points.
So the involution does not preserve the divisor class.

</details>

We can still ask which **individual functions** satisfy $f=\sigma^*f$.
A fixed function has equal values on each pair. This suggests testing the encoder on exactly those inputs that agree within pairs.

## Finding the four sums in the matrix

Work over $\mathbb F_2$ with indices starting at zero.
Order each pair by physical index, then sort the pairs by their first index.
For outputs, take the jet orders in turn.
Let $I$ duplicate each of 32 values into both positions of its pair.
Let $L$ XOR the two outputs of each pair.
If $u$ contains the 32 common values, the vector of 79 differences is $Cu$ with

$$
C=LMI\in\mathbb F_2^{79\times32}.
$$

Every row of $M$ has even weight, so the constant input lies in the kernel for any pairing.
We can check the much larger kernel for this pairing directly.

Each entry of $C$ is the parity of a two-by-two block of $M$.
For output pair $(i,j)$ and input pair $(a,b)$ this is

$$
M_{ia}+M_{ib}+M_{ja}+M_{jb}.
$$

XOR the paired rows, then XOR the paired columns.
Bit $k$ of the resulting mask selects input pair $k$.
Here are the first four rows of $C$.

| First-order indices | Mask |
|---|---|
| 0 and 3 | `7fc21cb9` |
| 1 and 2 | `555a6aa5` |
| 4 and 7 | `3cc3cccc` |
| 5 and 6 | `aaa5955a` |

Call this matrix of four rows $H$.
The test enumerates the 16 subset sums of these rows.
All are distinct, so the rows are independent.
The set of distinct rows of $C$ equals this set of sums.
Hence $\operatorname{rank}C=4$ and $C=WH$.
Each row of $W$ selects the unique subset for that difference.

### Why compute the four sums once?

Each entry of $Hu$ is the XOR of the input values selected by one of the four masks above.
The same entry contributes to many rows of $Cu$.
Count the ones in each column of $W$ in the order of the four masks.
The totals are **38, 35, 39 and 35** across the 79 differences.
For example, the first-order differences at pairs $(0,3)$, $(13,14)$ and $(56,59)$
all select just the first sum, with mask `7fc21cb9`.
These counts describe the formulas before Paar synthesis. They do not count machine instructions.

Since $C$ has 32 columns and rank four, its kernel has dimension $32-4=28$.
This kernel consists of the pair values for which the local coefficients agree within every pair.
The function calculation below identifies this kernel with the fixed interpolants.

## Extending the calculation to unequal pairs

The restriction matters. On arbitrary inputs the 79 differences have rank 36, as the test checks by binary elimination on $LM$.
Collect the first members of the input pairs in $u$ and the second members in $v$.
Compute $s=u+v$.
Let $J$ place its argument in the second position of each pair and zero in the first.
In pair order $(u,v)=(u,u)+(0,s)$, so $x=Iu+Js$.
Write $d$ for the differences. By linearity,

$$
d=LMx=\underbrace{W(Hu)}_{\text{shared part}}+\underbrace{(LMJ)s}_{\text{correction}}.
$$

At fixed $s$, varying $u$ changes the differences through the four rows of $H$.
For the three pairs above the shared part is identical, while the masks applied to $s$ are distinct.
The change of variables is invertible.
The correction therefore has rank 32 by the following bounds.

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
This recovers $Mx$ in its original order. The representatives still use the full vector $u$.
Any linear factorization of $C$ through $k$ shared sums requires $k\ge4$, since $C$ has rank four.
Four sums therefore achieve the minimum width for this factorization of $C$.
The rank argument leaves open the minimum number of XORs for the complete encoder.

### A case where the correction changes the answer

Consider the first-order pair at indices 9 and 10.
A mask acts by taking the parity of its intersection with an input.
The difference is the XOR of `96665996` applied to $u$ and `aa10e49e` applied to $s$.
The first mask is the XOR of rows 2 and 3 of $H$ with indices starting at zero.
The second takes just the columns for the second members of the input pairs.
Set only input 1, the first member of pair $(1,2)$.
Then only bit 1 is set in each of $u$ and $s$.
Each term gives one, so the actual difference is zero.
Omitting the correction would give one.

## Why the kernel has dimension 28

The matrix gave us the rank first. The quotient curve explains why the kernel is so large.

### The geometric bound

Let $X$ be the genus-95 curve and $Z=X/\langle\sigma\rangle$ its quotient by the involution.
The fixed functions in $\mathcal L_X(D)$ form the intersection $\mathcal L_X(D)\cap\mathbb F_2(Z)$.
The quotient has genus 43.

<details>
<summary>Computing the genus by Riemann–Hurwitz</summary>

The original cover has degree eight over a base curve of genus four.
Riemann–Hurwitz gives the degree of the different as $188-8\cdot6=140$.
The cover is Galois. All points over a given base point have the same ramification index.
Appendix A identifies $Q_{10}$ as the only ramified point over its image, so it is the only point above it.
The two points have the same degree, so the ramification index is eight.
The inertia group has order eight. In characteristic two it coincides with wild inertia.
The first two lower ramification groups therefore both have order eight.
They account for all $10(7+7)=140$ by the different formula.
Intersecting the lower groups with $\langle\sigma\rangle$ gives a different of degree $10(1+1)=20$ for $X\to Z$.
Thus $188=2(2g_Z-2)+20$ gives $g_Z=43$.

</details>

For each point of $Z$, divide the coefficients of $D$ at the points above it by the corresponding ramification indices.
Round down and take the minimum. This defines a divisor $D_{\downarrow}$ on $Z$.
Pullback multiplies valuations by the ramification index, so these are exactly the constraints on a fixed function.
At $Q_{10}$ the ramification index is two. At the orbits of $A_8$ and $B_{10}$ it is one.
The three contributions are $16/2=8$, $\min(1,0)=0$ and $\min(-1,0)=-1$.
The resulting divisor has degree $8\cdot10-10=70$. Riemann–Roch gives

$$
\dim\mathcal L_Z(D_{\downarrow})\ge 70+1-43=28.
$$

Evaluation at the 64 input points is an isomorphism by (A.5).
If local parameters and scalings respect $\sigma$, fixed functions have equal coefficients at paired points.
The vector of 32 common values then lies in $\ker C$, which gives **an upper bound** of $32-28=4$ on the rank.

Under the same compatibility condition the converse follows from the number of zeros.
If the values and the first two coefficients agree at every pair, the difference $f+\sigma^*f$ for $f\in\mathcal L_X(D)$
vanishes to order at least three at all 64 points. Its poles are bounded by
$\max(D,\sigma^*D)=16Q_{10}+A_8+\sigma^*A_8$, of degree $16\cdot10+2\cdot8=176$.
Since $3\cdot64=192>176$, this difference must vanish identically.
The next calculation checks the equivalence in the actual coordinates without assuming compatibility.

### Checking the kernel in Flock's coordinates

Let $f$ interpolate $Iu$ in the [published basis](https://github.com/succinctlabs/AG-skip-Verification-Certificate/blob/84f045a08292b4a3dadc0cbf257f391fe9641fc5/F2_human_audit/F2_genus95_candidate_base_evaluator_polynomials.sage#L1-L14).
The certificate uses an effective representative of $D$.
The change of representative preserves fixed functions, as checked below.
A multiplier taking the value one at each input point need not preserve the higher coefficients there.
We therefore compare the two kernels directly.
Write $Uu$ for the numerator coefficients of $f+\sigma^*f$ over the common denominator.
The denominator depends only on $x$.
For each of $1$ and $z_1$, write its coefficient in the numerator as

$$
a+bz_3+cz_2+dz_2z_3.
$$

Flipping both variables and adding the original gives $b+c+d+d(z_2+z_3)$.
The coefficients are polynomials in $x,y$ with $y$ degree below four.
Appendix B.1, equation (B.2) and the following basis argument give 32 independent monomials over $\mathbb F_2(x)$.
Thus the function vanishes exactly when each polynomial coefficient vanishes.

The test reads `BASE_GAMMA_SLOT_MASKS` in the order used by `evaluator.rs`.
It forms the masks for $b+c+d$ and $d$ and restricts each mask to paired inputs.
Their distinct values are exactly the same 16 masks as before.
In particular

$$
\ker U=\ker C,\qquad \dim\ker C=28.
$$

Equal ranks alone would allow different kernels. Here the distinct row masks coincide, so the row spaces coincide.
For the unique interpolant $f$ of $Iu$ we have

$$
Cu=0 \quad\Longleftrightarrow\quad Uu=0
\quad\Longleftrightarrow\quad f=\sigma^*f.
$$

Every fixed function takes equal values within pairs, so this accounts for all of them.
The geometric lower bound of 28 is exact for this divisor.

<details>
<summary>Why the effective divisor preserves the fixed functions</summary>

The [certificate](https://github.com/succinctlabs/AG-skip-Verification-Certificate/blob/84f045a08292b4a3dadc0cbf257f391fe9641fc5/F2_human_audit/R_matrix_F2_genus95_candidate.sage#L4-L9)
uses $D+\operatorname{div}(t)$, where $t$ takes the value one at all input points.
By (A.5) these values determine $t$ uniquely in $\mathcal L(D)$.
Here is a way to check that it comes from the base curve.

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
The second therefore has valuation three for $N$.
Since $q$ has order one at both places, $t$ has order $-2$ at the first and $1$ at the second.
Pullback gives pole order 16 at $Q_{10}$ and a zero at $B_{10}$.

At the finite rational points substitute $x=0$ or $x=1$ to get $t=1$.
At infinity $y$ has pole order seven and $x$ has pole order four by the quartic.
The leading term of both numerator and denominator is $x^{10}$.
Hence $t$ is regular there with value one, and there are no other poles.
Division by $t$ carries $\mathcal L(D)$ to the effective representative and preserves invariance because $\sigma$ fixes $x,y$.

</details>

## What the factorization saves

Flock already uses Paar's greedy algorithm to generate `slp_derived.rs`.
The paired generator calls the same pass on $H$ and then on the representatives and differences together.
Keeping the correction inside that joint pass lets Paar share partial sums across both kinds of outputs.
Both generators read `R_ROWS[64..]` and emit the 158 output rows followed by two zeros.
At each step the pass selects the wire pair that occurs together in the most rows.
It breaks ties by the lexicographic order of local wire numbers.
When no pair occurs twice, each row combines its remaining wires in increasing order from left to right.

| One operand | Input XORs | Sums $Hu$ | Joint synthesis | Recovery | Total XORs | Depth |
|---|---:|---:|---:|---:|---:|---:|
| Original coordinates | 0 | 0 | 1,805 | 0 | 1,805 | 13 |
| Both pairings | 32 | 0 | 1,539 | 79 | 1,650 | 14 |
| Both pairings with $Hu$ | 32 | 34 | 1,456 | 79 | 1,601 | 14 |

The last two circuits use the same input coordinates, representatives and reconstruction.
The last circuit computes $Hu$ once. It clears the low 32 bits of each difference mask and selects the shared sums with bits 64 through 67.
It keeps the 32 correction bits and all representative masks.
Joint synthesis uses 83 fewer XORs. Computing $Hu$ costs 34 XORs.
That leaves **49 fewer XORs** for this basis and synthesis rule.
Both pairings together account for the other 155.
Depth counts binary XORs on the longest path.
These counts depend on the basis and the synthesis rule. Execution time also depends on the compiled code and the workload.

For each paired design the generator checks all 64 basis inputs in parallel by propagating wire masks through the gates.
The results must equal the 158 rows of $M$ in order followed by two zeros.
Linearity extends this check to every input.
Run the generator with the default features to write `slp_pair.rs`. To emit the pairing control instead, set `AG_PAIR_CONTROL` to a new file path.

```sh
cargo test --locked --release -p flock-core --lib _generate_straight_line_program_paired -- --ignored --nocapture
```

## Selecting the circuit

The `ag-pair-1601` feature selects `slp_pair.rs` in place of `slp_derived.rs`
at compile time on AArch64. Both implement the same function on 128 messages per call.
The default build still uses the original circuit. Other targets do not compile this NEON kernel.
The generated code has no runtime permutation, matrix lookup or feature check.
The two padding slots are zero just after encoding. The local product can write
nonzero values there, so only its first 158 output slots enter the message.

Run `cargo test --locked -p flock-core --lib generated_encoders_match_source`
on any host to compare both generated programs with the checked-in files.

### Native checks on AArch64

Run the encoder and AG skip tests with each circuit.
The basis test packs the 64 unit vectors in both halves of a SIMD plane.
It checks all 160 encoded rows against `derived_m()` and compares the 158
local product coefficients with `product_code_message` for all 4,096 basis pairs.

```sh
cargo test --locked --release -p flock-core --lib -- genus95_curve_code:: zerocheck::ag_skip::
cargo test --locked --release -p flock-core --features ag-pair-1601 --lib -- genus95_curve_code:: zerocheck::ag_skip::
```

### Comparing the two builds

The existing `ag_breakdown` benchmark includes a padded round-one kernel
with 92 of 128 columns live. Run both builds on the same AArch64 host.
This metric includes the product and fold. It does not isolate encoder time.

```sh
RAYON_NUM_THREADS=10 cargo bench --locked -p flock-prover --bench ag_breakdown -- 30 5
RAYON_NUM_THREADS=10 cargo bench --locked -p flock-prover --bench ag_breakdown --features flock-core/ag-pair-1601 -- 30 5
```
