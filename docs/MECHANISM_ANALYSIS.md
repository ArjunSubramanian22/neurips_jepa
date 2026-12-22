# Which error propagates?

At step 5 write the predicted pair as m ± d and the two online observed representations as M ± D. Replacing m by M corrects shared drift. Replacing d by D corrects contrast. Continue with the original actions through step 10 and use EMA targets for scoring. Observed states supply privileged information for diagnosis. The partial repairs may lie outside the encoder range.

The [64-episode screen](../reports/icml27/mechanism.log) preceded the [frozen fresh test](../icml27/confirm.md). The latter used simulator seed 2707 and 128 new trajectories with five historical training seeds. Mean cosine on VICReg moved from .347 open to .371 after center repair, .541 after contrast repair, and .594 after both. Correcting contrast instead of center improved cosine by .170 [.154, .187] but raised endpoint MSE by .148 [.126, .171]. Equal paired correction lengths gave +.177 cosine and +.095 MSE. On MSE-trained models, the cosine difference was +.019 [.016, .022] and the MSE interval crossed zero.

An exploratory follow-up used the same trajectories. Substitute D scaled to the length of d or d scaled to the length of D. Direction repair beat length repair by .195 [.179, .211] for VICReg and .023 [.020, .027] for MSE. Shortening the larger correction along its straight chord to match the smaller gave .050 [.041, .060] on VICReg. This interpolation can change length, so only the full rotation isolates direction.

On the released DINO-WM, insert the repair after block one into the joint visual and proprioceptive prediction. Keep the earlier shared input, predict two more blocks, and score visual patches. On 64 new starts (52000–52063), contrast minus center was −.0063 [−.0088, −.0040]. On separate starts (53000–53063), direction minus length was +.0094 [.0012, .0208]. Here open averaged .9042, direction .9080 and length .8986. The comparison partly reflects a worse length correction. These are separate panels and the predictor has two-frame memory. See [all outcomes](../reports/icml27/effects_all.csv).

## What the algebra implies

For endpoint errors e₁,e₂, mean squared Euclidean error is ||(e₁+e₂)/2||² + ||(e₂−e₁)/2||². This makes the two terms orthogonal in pair space. After another shared affine transition F(z,a)=Az+Ba+b, the future contrast depends only on d and the actions. Correcting m cannot change it. More generally the derivative of the future contrast with respect to m is J₂−J₁, the difference between the two continuation Jacobians. A reproducible center effect therefore rules out an exactly shared affine continuation on those states, up to numerical and coordinate effects. It does not identify which layer or training term caused the effect.

Let the target and predicted chords be u and v. Swapping the two predicted endpoints increases summed squared error by 2 u·v. Cosine sign answers this balanced two-way assignment question exactly. Independent nearest-goal choices also depend on the predicted midpoint. A common translation leaves cosine perfect while moving both predictions to one side of both goals. Thus direction alone cannot certify even two independent goal choices. Moreover for ratio r>0 and normalized squared error e, c=(1+r²−e)/(2r). Adding c to exact r,e tests the functional form of a restricted estimator. It cannot add information to an unrestricted one. The historical baseline used absolute log-ratio, losing the above/below-one sign.

The completed factorial appears below. Teacher forcing supplies previous branch information. Its high score alone does not prove a transition defect. A frozen encoder crossover with retrained predictors would still be needed to isolate the representation contribution in the original system.

## Exact temporal accounting

Use the same online observation coordinates for teacher states and terminal targets. Fix both action sequences, starting state, and model. Write the observed states as $M_t\pm R_t U_t$ and their one-step predictions from the **true history** as $m_t\pm r_t u_t$. The two unit vectors are signed from branch zero to branch one. At step $t$ insert predicted components indexed by a subset $S$ of $\{C,L,A\}$ (center, half-length, direction) into the observed pair. Continue both paths open, holding the earlier history and future actions fixed. For DINO-WM the full injected state includes proprioception and the loss reads visual tokens only.

Let $E_t(S;h)$ be squared error of the resulting difference at $h$, divided by squared observed difference at $h$. In code, masks 1,2,4 insert C,L,A. The exact one-at-a-time benefit for center correction is $E_t(7;h)-E_t(6;h)$. Its sign is positive when the correction reduces error. It vanishes identically at $h=t$ for a linear observation readout. Length and direction affect the measured quantity immediately, so the same assertion fails for them. This difference is central to the [identity control](IDENTITY_NULL.md).

**Proposition 1.** If the teacher prefix restores all state needed for the next prediction, the sum of the signed contributions over stages and components equals open loss at any fixed $h$. To see this, average the marginal loss added by component $i$ over all six orders within step $t$. Equivalently,

$$
\phi_{t,i}=\sum_{S\not\ni i}\frac{|S|!(2-|S|)!}{6}\,[E_t(S\cup\{i\};h)-E_t(S;h)].
$$

Every order telescopes from 0 to 7. Also $E_t(0;h)=E_{t+1}(7;h)$ since both roll from truth through $t$. The first full mask yields the uncorrected rollout and the last empty mask has zero loss. Summing proves the result. With a different terminal encoder the right side must subtract a reference mismatch. For stochastic transitions one must share suffix innovations pathwise or state the identity in expectation. A hidden recurrent state left uncorrected invalidates the splice. We do not apply it to RSSM.

**Interactions.** The within-stage nonadditive residual is $E(7)-E(1)-E(2)-E(4)+2E(0)$, including all pair and triple terms. A component's final marginal can differ from its allocation. For example $\phi_A-\phi_L=[E(4)-E(2)+E(5)-E(3)]/2$. A sign reversal between the two background centers makes a comparison sensitive to interactions. The order convention is symmetric within a step and chronological across steps. The [order audit](ORDER_SENSITIVITY.md) illustrates how alternative allocations change rankings. The signed contributions are never probabilities.

**Proposition 2.** For fixed branch continuations $F_\pm$ at a given intervention, a common shift $q$ induces a response change

$$
\delta=\int_0^1[J_+(z_++s q)-J_-(z_-+s q)]q\,ds.
$$

This follows by integrating along the two segments when the compositions are absolutely continuous and differentiable along the paths. A contrast shift instead gives the sum of Jacobians evaluated on oppositely shifted segments. The derivative of a suffix is a product in reverse temporal order. For a one-step Jacobian pair write $P=(J_++J_-)/2$, $Q=(J_+-J_-)/2$. Perturbations of midpoint and half-difference propagate to first order by the block matrix with P on both diagonals and Q off diagonal. Its product over time admits repeated cross-channel transfers. For instance the two-step midpoint-to-contrast block is $Q_2P_1+P_2Q_1$. The two terms can cancel. Under spectral norm the product is bounded by the product of the larger branch norms at each step, by the orthogonal sum/difference change of basis. For additive actions and a common affine state matrix, every Q vanishes exactly. Distinct action-conditioned affine matrices suffice for transfer without curvature.

**Proposition 3.** With terminal predicted-minus-true chord $b$ and target norm $D>0$, a midpoint correction harms normalized response error exactly when $2 b^\top\delta+\|\delta\|^2>0$. If $K$ bounds the integrated difference of suffix Jacobians in operator norm, absolute change is bounded by $(2\|b\|K\|q\|+K^2\|q\|^2)/D^2$. For nonzero predicted chords write $r,c$ for the terminal ratio and cosine and primes for corrected values. The same change is exactly
$$
(r'-r)(r'+r-c'-c)-(c'-c)(r'+r).
$$
This symmetric allocation separates magnitude and directional changes. Increasing ratio when $r>c$ and $c'\le c$ is sufficient for harm. Geometry alone cannot forecast the sign of the induced change in ratio.

**Identical observations, opposite answers.** Suppose a scalar predicted pair is $(0,2)$ at an intermediate stage and $(-2,2)$ at the end. Observed pairs are $(-1,1)$ both times. Define independent branch continuations through the two predicted endpoints with slopes $(1,3)$ or $(3,1)$ in branch order. All unmodified paths, endpoint errors and terminal replacements coincide. Correcting the intermediate midpoint shifts both inputs by $-1$. The predicted final difference becomes 2 or 6, so normalized loss moves from 1 to 0 or 4. No statistic of the unperturbed paths and terminal replacements alone identifies this sign. An intermediate query can. This limitation does not apply to prior work that already queries intermediate states.

## Observed signed budgets

[Exact aggregates](../reports/icml27/stage_comparison.csv) and [per-stage estimates](../reports/icml27/stage_profile.csv) use observed prefixes. The 3141 screen retained 191 of 192 particle starts under the complete chord criterion. Parenthetic intervals for direction minus length use 97.5% crossed resampling per particle family. The DINO-WM comparison is descriptive at 95%.

| Predictor | Center | Length | Direction | Open loss | Direction minus length |
|---|---:|---:|---:|---:|---|
| Particle VICReg | −2.144 | 1.553 | 2.451 | 1.860 | .897 [.744,1.087] |
| Particle MSE | .017 | −.006 | .265 | .276 | .271 [.248,.296] |
| DINO-WM | .031 | .002 | .131 | .163 | .129 [.112,.151] |

In VICReg the center term offsets roughly 54% of the positive direction and length sum. On MSE, length offsets some loss. The mean center allocation has the same sign at every nonterminal step in each particle family. The DINO-WM direction contribution is largest yet its block-one center correction reduces terminal loss by .0158 on average. A one-step oracle comparing center versus direction gains .0126 against always choosing direction there and loses .0018 against always choosing center. On VICReg the gain over always choosing direction is essentially zero. A signed sum measures accounting, not an optimal repair policy.

## Fresh midpoint test

For fresh dump 3182, t=5 after an observed prefix and H=10, [paired effects](../reports/icml27/endpoint_mechanism.csv) use corrected minus original loss. Each of 128 starts times five VICReg models shows an increase. Its mean is .327 [.289,.372], seed means .311–.370. Full state replacement improves by .200. Half correction costs .157, reflection improves by .251, an equal-norm random displacement improves by .050 and a length-matched donor improves by .016 on average. The paired excess over random is .377 [.331,.432] and over donor .343 [.300,.396]. The latter uses 64 reciprocal donor groups. Target replacement using the EMA center still costs .326. Changing just the outcome encoder to EMA costs .327. Starting from accumulated open predictions instead of a teacher prefix costs .807 [.696,.926]. The paired MSE local effect goes the other way at −.00189 [−.00328,−.00056].

In VICReg, the terminal motion energy contributes .070 and its alignment with preexisting error contributes .257. The symmetric magnitude term is .330 [.294,.375], the directional term −.003 [−.010,.003]. The baseline has mean ratio 1.417 and cosine .531. All 640 paired comparisons satisfy r>c and the correction increases r. This is a conditional magnitude amplification effect with negligible mean rotation. For MSE the mean ratio is .969, cosine .869 and the correction raises r on only 40% of pairs. A next-step sign rule always skips correction on fresh VICReg, matching the best fixed policy with zero incremental gain. See [all modes](../reports/icml27/sign_jepa_effects.csv), [MSE](../reports/icml27/sign_mse_effects.csv) and [rule](../reports/icml27/sign_rule.csv). Both interventions require observations from the privileged branch pair. They do not identify the training cause or imply deployment gains.

## Moving the change in command

The largest late directional contribution in the initial screen coincided with replacing the command after eight steps. This suggested a test the original endpoint comparison could not resolve. On 128 independent simulator starts we kept the same two command values A and B within start. Compare holding A with switching to B at step 5, 7 or 9 for the full suffix, each paired with force reversal. Replay verified identical pre-switch observations byte for byte. At seven we separately switched force and contact point. See [fixed protocol](../icml27/switch.md) and [crossed results](../reports/icml27/switch/estimates.csv). No starts were lost.

| Change in directional attribution to H10 | VICReg | MSE |
|---|---:|---:|
| At switch 5 | .028 [−.018,.073] | .015 [.008,.022] |
| At switch 7 | .096 [.061,.129] | .032 [.025,.040] |
| At switch 9 | .162 [.138,.188] | .071 [.058,.085] |
| Mean at switch, primary 97.5% intervals | .095 [.066,.124] | .039 [.033,.047] |
| Local excess over neighboring stages | .076 [.059,.093] | .030 [.025,.035] |
| Mean at switch using a common energy denominator | .105 [.090,.120] | .039 [.033,.045] |
| Force main effect at 7 | .063 [.028,.096] | .022 [.016,.028] |
| Contact location main effect at 7 | .033 [.019,.051] | .010 [.006,.015] |
| Force × position interaction at 7 | −.037 [−.058,−.019] | −.006 [−.012,−.0002] |

Local excess subtracts the average of the two adjacent-stage differences from the difference at the switch. It is positive for each tested timing in both families. The raw VICReg step-five contrast alone is uncertain. The mean change at the switch for a single direction repair is .098 and .039. The corresponding change in open loss is .122 and .078. These are different estimands. The stage effect is consistent with a disruption by a change of command, including changes to contact alone. It does not imply a particular share of the overall loss change. B was sampled at the original later state. Its contact effectiveness can change when applied earlier. Later switches also leave less time to recover. These factors prevent inferring an intrinsic decay rate.

**Onset versus maximum.** The [complete difference curves](../reports/icml27/switch_effects.pdf) show that the upward change begins at the switch. For switches at steps five and seven the largest mean difference occurs at step eight in both families. With a switch at nine it occurs at nine. The local excess is a discrete second difference, not a test that the value is greater than each neighbor. Earlier allocations can change before the branch histories diverge because the same innovation faces a different future continuation and terminal target.

## Matched training results

**Which term drives harmful correction?** At fixed prediction weight 25, adding the variance term increases the mean step-five repair cost at epoch 200 by .294 [.246,.348] averaged over covariance settings. The three within-ID estimates are .251, .304 and .327. Covariance gives −.0005 [−.029,.026] and the interaction .010 [−.045,.065]. Changing only prediction weight gives −.0012 [−.0034,.0012]. These are mean paired differences across the same 64 validation episodes. See [design](../icml27/trajectory.md), [contrasts](../reports/icml27/learning/paired_effects.csv) and [per-seed trajectories](../reports/icml27/learning/matched_trajectories.csv).

![Training trajectories of response cosine, size and harm](../reports/icml27/trajectories.png)

The following are means of three within-seed medians. The intervention starts from the observed step-four state, corrects the shared error immediately after prediction at five and continues to the EMA target at ten. Open predictions supply the other two columns of diagnostics.

| Epoch 200 recipe | H10 cosine | H10 size ratio | Repair cost | Seeds with decline / excessive size / harm / joint criterion |
|---|---:|---:|---:|---:|
| MSE | .857 | .963 | −.0005 | 0 / 0 / 0 / 0 |
| Weighted MSE | .859 | .974 | −.0011 | 0 / 0 / 0 / 0 |
| Weighted plus variance | .557 | 1.627 | .2428 | 1 / 3 / 3 / 0 |
| Weighted plus covariance | .651 | .719 | −.0065 | 1 / 0 / 0 / 0 |
| Weighted plus both | .318 | 1.235 | .2677 | 3 / 1 / 3 / 2 |

Decline is at least .2 between median one- and ten-step cosine. Excess means H10 ratio above 1.25 and harm means median change above .01. Joint requires decline and both size ratios in [.75,1.25]. [First observed crossings and reversals](../reports/icml27/learning/thresholds.csv) show that only full VICReg ever meets the joint condition. All three meet it at 100. One exits by 200, with H10 ratio 1.323.

**When does it emerge?** Full VICReg median repair cost averaged across IDs is .742, .006, .056, .116, .160 and .268 at epochs 8, 25, 50, 100, 150 and 200. The early transient is large and seed dependent. Each seed median increases at all measured intervals from 50 onward. From 25 to 100, mean CPU validation objective decreases from 33.43 to 24.00 in the sense that every seed improves, while H10 cosine drops from .782 to .396. Prediction error alone worsens from .035 to .134. Therefore monitoring the full objective can be misleading even when its invariance term is informative. The variance-only arm also shows harm despite substantial size inflation. This separates a near-unit ratio from the cause of the repair effect within this recipe. The training manipulation changes encoder and predictor jointly. Three IDs and one fixed dataset do not establish a universal regularizer effect.
