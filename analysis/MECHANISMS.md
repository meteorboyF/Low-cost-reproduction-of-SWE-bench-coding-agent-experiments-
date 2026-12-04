# How free-form E4B rollouts end (RQ6 groundwork)

Share of rollouts by outcome. 'format error: 2+ actions' = mini-swe-agent's RepeatedFormatError after replies with two or more command blocks; 'submitted empty' = the agent submitted with no change; 'ran python/tests' = any executed command invoked python/pytest/the test runner.

| setting | rollouts | resolved % | wrong patch % | submitted empty (gave up) % | format error: 2+ actions % | format error: 0 actions % | format error: other % | step limit % | context window % | other % | ran python/tests % | turns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dente et al. E4B (think on, T 1.0, bf16, L40S) | 540 | 14.6 | 58.7 | 26.5 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 8.1 | 11.1 |
| Dente et al. E2B (think on, T 1.0, bf16, L40S) | 540 | 5.0 | 38.7 | 47.0 | 1.5 | 4.3 | 1.3 | 1.7 | 0.6 | 0.0 | 6.9 | 11.2 |
| ours E2B bf16 (MangoLab): think on, T 1.0 | 540 | 4.6 | 41.5 | 44.6 | 0.9 | 3.5 | 1.7 | 2.6 | 0.6 | 0.0 | 6.7 | 11.9 |
| ours bf16 (Colab L4): think on, T 1.0 | 540 | 15.9 | 53.7 | 25.7 | 4.4 | 0.0 | 0.0 | 0.2 | 0.0 | 0.0 | 8.1 | 13.2 |
| ours bf16 (Colab L4): think off, T 1.0 | 540 | 10.9 | 43.5 | 17.8 | 27.6 | 0.0 | 0.0 | 0.2 | 0.0 | 0.0 | 4.8 | 10.9 |
| ours bf16 (Colab L4): think off, T 0.2 | 540 | 11.9 | 40.7 | 21.1 | 25.4 | 0.2 | 0.6 | 0.2 | 0.0 | 0.0 | 5.7 | 11.5 |
| ours 4-bit (MangoLab): think on, T 1.0 | 360 | 11.4 | 49.4 | 34.4 | 3.9 | 0.8 | 0.0 | 0.0 | 0.0 | 0.0 | 10.8 | 13.2 |
| ours 4-bit (MangoLab): think off, T 1.0 | 360 | 12.8 | 36.7 | 21.4 | 28.9 | 0.0 | 0.0 | 0.0 | 0.3 | 0.0 | 6.9 | 10.7 |
| ours 4-bit (MangoLab): think off, T 0.2 | 360 | 11.1 | 39.2 | 20.6 | 28.3 | 0.6 | 0.0 | 0.0 | 0.3 | 0.0 | 6.7 | 10.9 |
