# Benchmark Results

Run: wavlm-large-adapter-si-ta-200h-v2-b16-localkm

Tasks: asr, sid, er, sd, asv, ic

Seeds: 0,1,2


| Upstream | ASR | SID | ER | SD | ASV | IC |
|---|---|---|---|---|---|---|
| wavlm-large-adapter-si-ta-200h-v2-b16-localkm | 0.723 ± 0.077 | 0.821 ± 0.002 | 0.426 ± 0.010 | 0.053 ± 0.025 | 0.151 ± 0.012 | 0.672 ± 0.214 |
| wavlm-large-frozen | 0.728 ± 0.068 | 0.841 ± 0.016 | 0.398 ± 0.009 | 0.063 ± 0.021 | 0.166 ± 0.014 | 0.662 ± 0.216 |
| xlsr300m-frozen | 0.742 ± 0.087 | 0.884 ± 0.005 | 0.405 ± 0.023 | 0.059 ± 0.018 | 0.132 ± 0.016 | 0.607 ± 0.255 |
| mhubert147-frozen | 0.722 ± 0.090 | 0.741 ± 0.026 | 0.406 ± 0.004 | 0.127 ± 0.067 | 0.196 ± 0.009 | 0.646 ± 0.228 |

