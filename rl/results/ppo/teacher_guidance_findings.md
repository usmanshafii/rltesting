# Teacher-guidance variants (thread "Strengthen the privileged teacher", 2026-12-02)

All students: 5M steps, seeds 2-6, recipe of g_priv (action_repeat 5, gamma 0.99, ent 0.001, lr 5e-4, conv actor,
look-target actions), test set 1,000 episodes, sampled actions. Paired two-level bootstrap (`rl.scripts.compare_arms`,
full output `compare_guidance_variants.txt`). Teacher for g_tgrl and g_adv: teacher_gated_s101, as g_priv.

| arm | what changes vs g_priv | return | confirm_c | false/h | hard slice |
|---|---|---|---|---|---|
| f_symmetric | plain PPO, no teacher | 0.307 | 0.839 | 6.00 | 0.061 |
| g_priv | fixed KL weight 1, fading to 0 at half the run, o-masked | 0.331 | 0.855 | 6.26 | 0.135 |
| g_ctrlm | g_priv with the matched blind teacher | 0.342 | 0.844 | 5.67 | 0.090 |
| g_tgrl | TGRL-style adaptive weight vs the plain-PPO learner on the same episodes (no fade, cap 2) | 0.306 | 0.854 | 5.79 | 0.121 |
| g_adv | ADVISOR-style per-step imitability weight (alpha 1) | 0.338 | 0.851 | 5.84 | 0.106 |
| g_rej (1 seed) | Filter-1 teacher (sees clouds) + drone-free guidance + ADVISOR | 0.319 | 0.839 | 6.07 | 0.112 |

Paired differences (95 % CI, seeds agreeing):
- g_tgrl - g_priv: return -0.025 [-0.043, -0.007] 5/5 **shown worse**; confirm_c 0.000; false/h -0.47 (not shown).
- g_adv - g_priv: return +0.007 [-0.011, +0.025]; confirm_c -0.003; false/h -0.41 (all not shown).
- g_adv - f_symmetric: return +0.031 [+0.009, +0.053] 5/5 shown (as g_priv's own gain over plain PPO).

Reading: neither an adaptive teacher weight nor an imitability weight improves on the fixed fading weight. The TGRL
weight sat at its cap (2) for the first 1.2-2.4M steps in every seed (the guided student beats the early plain
learner), then fell in four seeds (to 0.0-1.6 by the end) and stayed at 2 in one, so guidance was stronger and lasted
longer than g_priv's fade, and cost return. The cloud-seeing RL teacher (teacher_f1_s101: test confirm
0.704, confirm_c 0.866, 3.4 false/h vs plain PPO 6.0) is a better teacher on false alarms, but its student (1 seed)
did not inherit that.

Scripted privileged search teacher: see `teacher_probe.md` (dev confirm_c 0.921 vs blind twin 0.759; hard slice 0.568
vs 0.000). At full KL strength (weight 1, eps 0.1, also guiding drone-free episodes) its students collapsed to near-zero
return by 3M steps and were stopped. 1M-step dev sweep (seed 2):

| setting | confirm_c | false/h | return |
|---|---|---|---|
| plain PPO | 0.880 | 3.44 | 0.285 |
| KL 0.1, eps 0.1, o + drone-free mask | 0.711 | 0.00 | 0.045 |
| KL 0.3, eps 0.5, o + drone-free mask | 0.717 | 0.86 | 0.062 |
| KL 1.0, eps 0.5, o + drone-free mask, ADVISOR 1 | 0.723 | 0.00 | 0.056 |
| KL 0.3, eps 0.5, o mask only | 0.861 | 2.80 | 0.246 |

Guiding on drone-free episodes teaches the student the teacher's "stay wide" (no false alarms, but few confirmations):
the teacher's zoom-in decision rests on the privileged maps, which the student cannot see (the imitation gap). The
o-mask-only setting is being run for 5 seeds against its blind twin (arms g_psc, g_bsc).
