# Scripted search teachers: probe (2026-12-02)

Student environment (confirmation on the student's RGB + uncooled-LWIR evidence), privileged cameras on the same head.
`python -m rl.scripts.probe_teachers <oracle|priv|blind> <dev|hard> '<settings>'`. Hard = the 89 student-confirmable
test drones plain PPO misses in at least half its seeds (`hard_slice_test_seeds.json`, from compare_arms).
confirm_c = confirmed share of student-confirmable drones; false = false confirmations (all episodes / drone-free).

| teacher | settings | set | confirm_c | false (all / drone-free) |
|---|---|---|---|---|
| oracle (truth) | | hard | 0.900 | 0 / 0 |
| privileged search | trig sum, z_search 1, t 0.2 | hard | 0.513 | 624 / - |
| blind search | trig sum, z_search 1, t 0.2 | hard | 0.256 | 782 / - |
| privileged search | trig priv, z_search 0, t 0.2 | dev | 0.933 | 1371 / 1136 |
| privileged search | trig priv, z_search 0, t 0.5 | dev | 0.903 | 63 / 0 |
| privileged search | trig priv, z_search 0, t 1.0 | dev | 0.861 | 68 / 0 |
| **privileged search (chosen)** | trig priv, z_search 0, t 0.5, w 0.3 | dev | **0.921** | 62 / 0 |
| privileged search (chosen) | same | hard | 0.568 | 69 / - |
| **blind twin (matched control)** | trig student, z_search 0, t 0.5 | dev | **0.759** | 0 / 0 |
| blind twin | same | hard | 0.000 | 0 / - |
| blind search | trig student, z_search 0, t 0.2 | dev | 0.831 | 67 / 60 |

Settings were chosen on the dev set (grade C). The privileged rule's lead over its blind twin is the privileged
cameras' share: they tell the head when a weak student signal is a drone worth zooming in on, and their clouds stay
quiet, so the teacher keeps its wide field over clouds. Both are used as KL targets for PPO students
(`rl/agents/scripted_teacher.py`, arms g_ps and g_bs).
