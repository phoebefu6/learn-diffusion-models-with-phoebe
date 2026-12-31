# Course map: learn-diffusion-models-with-phoebe

Question: how does a picture come out of noise?
Level 3 of 4, audience both, AI. Case: four constructed shapes made of dots. No company.

Tiers: **read** = passage read at the source (arXiv papers in the ar5iv HTML copy, read 2026-12-30). **abstract** = only the abstract was read, and the page says so. **computed** = engine and Python agree. **constructed** = made for teaching, labelled on the page. No paper was read from first page to last; the pages name the sections read.

## Coverage

| Session | Teaches | Main sources |
|---|---|---|
| 1 Destroying a picture on purpose | mixing sum, noise schedule, free training pairs | Sohl-Dickstein 2015; Ho 2020; Nichol and Dhariwal 2021 |
| 2 Learning to undo the noise | noise prediction loss, best guess is an average, error floor | Ho 2020; Song 2021 (score) |
| 3 Step by step back to an image | one reverse step, step count, DDPM and DDIM, straight paths | Song 2020 (DDIM); Lipman 2022; Esser 2024 |
| 4 Steering with words: guidance (bench) | dropped label, guidance scale, coverage against label match | Ho and Salimans 2022; Imagen 2022; Kynkaanniemi 2024 |
| 5 Latents: working small | encoder, latent diffusion, decoder, what is lost, transformer backbone | Rombach 2022; Peebles and Xie 2022 |
| 6 From image to video, and the limits | time attention, copying, physics, prompt failures, energy | Ho 2022 (video); Carlini 2023; Motamed 2025; Ghosh 2023 |

## Facts and tiers

| Fact | Tier | Source |
|---|---|---|
| "systematically and slowly destroy structure in a data distribution"; 2-d swiss roll in Figure 1 | read: abstract and Figure 1 caption | Sohl-Dickstein et al. 2015, 1503.03585 |
| T = 1000, 0.0001 to 0.02 linear; simplified loss; 35.7 million parameters (CIFAR10) | read: sections 2, 3.4, 4 in part | Ho et al. 2020, 2006.11239 |
| Linear schedule too noisy at the end for 64 x 64 and 32 x 32; skipping up to 20% hardly hurts | read: section 3.2 | Nichol and Dhariwal 2021, 2102.09672 |
| 10x to 50x faster; same start gives similar high-level features; quality comparable to 1000 steps in 20 to 100 | read: abstract, 4.1, 5.1, 5.3 in part | Song et al. 2020, 2010.02502 |
| Reverse process depends only on the score; an equivalent deterministic path | abstract | Song et al. 2020, 2011.13456 |
| Down to 4 steps by distillation, FID 3.0 on CIFAR-10 | abstract, plus one passage on small signal | Salimans and Ho 2022, 2202.00512 |
| Straight-line paths, faster training and sampling in their tests | read: abstract and section on optimal transport paths | Lipman et al. 2022, 2210.02747 |
| Rectified flow "not yet decisively established as standard practice" (March 2024) | abstract | Esser et al. 2024, 2403.03206 |
| Drop the label at random; (1+w) cond - w uncond; small w best FID, large w best IS; two network runs a step | read: abstract, 3.2, parts of 4 and 5 | Ho and Salimans 2022, 2207.12598 |
| High guidance improves text match and damages fidelity; predictions leave the training range | read: section 2.3 in part | Saharia et al. 2022 (Imagen), 2205.11487 |
| Guidance harmful at high noise, largely unnecessary at low noise, useful in the middle; FID 1.81 to 1.40 on ImageNet-512 | read: abstract, conclusion, toy example | Kynkaanniemi et al. 2024, 2404.07724 |
| Quality and coverage measured apart | abstract | Kynkaanniemi et al. 2019, 1904.06991 |
| Add noise to your own image, then walk back; more noise is more realistic and less faithful | read: abstract, Figure 3 passage | Meng et al. 2021 (SDEdit), 2108.01073 |
| Encoder/decoder, f = 4 to 16 good balance, cross-attention, weak where fine pixel accuracy is needed | read: 3.1, 3.3, 4.1, 5 in part | Rombach et al. 2022, 2112.10752 |
| 256 x 256 x 3 becomes 32 x 32 x 4; transformer replaces U-Net | read: abstract, parts of 3 and 4 | Peebles and Xie 2022, 2212.09748 |
| 400 million image and text pairs | abstract | Radford et al. 2021 (CLIP), 2103.00020 |
| 3D U-Net split over space and time; fixed block of frames modelled jointly | read: section 3 opening | Ho et al. 2022, 2204.03458 |
| Too little motion, long video costly | read: abstract, appendix A | Blattmann et al. 2023 (SVD), 2311.15127 |
| Best model 24.1 of 100; no significant correlation with visual realism as rated by an AI model (r = -0.46, p = .247, eight models) | read: abstract, discussion, figure captions | Motamed et al. 2025 (Physics-IQ), 2501.09038 |
| "case-based" generalisation; scaling alone insufficient | read: abstract, conclusion | Kang et al. 2024, 2411.02385 |
| 350,000 most-duplicated prompts, 500 images each, 94 extracted, 109 with manual check; 1,280 to 986 after removing duplicates | read: abstract, 4.2.2, 7.1 | Carlini et al. 2023, 2301.13188 |
| About 1.88% of random generations above the similarity threshold; authors call it an underestimate | read: abstract, section 9 | Somepalli et al. 2022, 2212.03860 |
| Perfect learning would only return training pictures; locality explains novelty | abstract | Kamb and Ganguli 2024, 2412.20292 |
| Best model 15% on relative position, 35% on attribute binding | read: introduction, 3.1, 5 | Ghosh et al. 2023 (GenEval), 2310.11513 |
| Mean 2.907 kWh per 1,000 images against 0.047 for text generation | read: abstract, Table 2, method | Luccioni et al. 2023, 2311.16863 |

## Bench canon (frozen 2026-12-30: 1,025 values, Python and JavaScript agree, largest gap 1.5e-13)

Network: 9,986 numbers, three hidden layers of 64, trained offline with seed 7, label dropped for 1 dot in 10, weights rounded to 5 significant digits. 100 levels, noise per level 0.001 to 0.2. A cloud is 400 dots. Rules set before any guidance result was seen: on the outline = within 0.10; 40 equal pieces; a piece is covered by 3 dots or more; label match = the asked outline is the nearest of four. Averages of seeds 1 to 5, 50 steps, no new noise.

| Shape | Measure | scale 0 | scale 1 | scale 2 | scale 3 | scale 4 | scale 6 | scale 8 | scale 12 |
|---|---|---|---|---|---|---|---|---|---|
| ring | label match | 28% | 95% | 95% | 85% | 74% | 50% | 37% | 31% |
| ring | on the outline | 33% | 98% | 100% | 99% | 89% | 32% | 31% | 2% |
| ring | covered | 59% | 98% | 97% | 93% | 84% | 34% | 11% | 3% |
| square | label match | 24% | 85% | 92% | 92% | 88% | 72% | 51% | 78% |
| square | on the outline | 38% | 95% | 100% | 100% | 99% | 88% | 84% | 85% |
| square | covered | 70% | 99% | 98% | 91% | 79% | 53% | 29% | 19% |
| triangle | label match | 26% | 87% | 91% | 89% | 90% | 80% | 75% | 47% |
| triangle | on the outline | 28% | 92% | 97% | 96% | 92% | 73% | 49% | 8% |
| triangle | covered | 52% | 98% | 96% | 87% | 80% | 50% | 41% | 9% |
| wave | label match | 22% | 94% | 99% | 99% | 99% | 99% | 86% | 13% |
| wave | on the outline | 15% | 94% | 99% | 100% | 76% | 40% | 27% | 2% |
| wave | covered | 22% | 100% | 95% | 82% | 62% | 18% | 11% | 3% |

Real dots, for comparison: label match ring 91%, square 91%, triangle 93%, wave 97%.
What the data says about the expected story: on the wave, label match stays at 99% while coverage falls from 100% to 18%. On the ring, label match peaks at scale 2 and then falls as well. The page says both.

| Steps (ring, scale 1) | DDIM on the outline / covered | DDPM on the outline / covered |
|---|---|---|
| 2 | 0% / 0% | 0% / 0% |
| 3 | 1% / 1% | 0% / 0% |
| 5 | 3% / 3% | 1% / 0% |
| 10 | 84% / 98% | 81% / 99% |
| 20 | 95% / 99% | 97% / 99% |
| 50 | 98% / 98% | 99% / 99% |
| 100 | 99% / 98% | 100% / 100% |

| Scale 8, push applied at | ring label / covered | square | triangle | wave |
|---|---|---|---|---|
| every level | 37% / 11% | 51% / 29% | 75% / 41% | 86% / 11% |
| levels 20 to 50 only | 97% / 97% | 88% / 91% | 83% / 53% | 97% / 58% |
| off at high noise only (0 to 50) | 37% / 13% | 50% / 31% | 81% / 37% | 85% / 11% |
| off at low noise only (20 to 100) | 95% / 82% | 89% / 81% | 86% / 48% | 97% / 48% |

On these dots the harm sits at LOW noise. Kynkaanniemi et al. found it at HIGH noise. The page states the disagreement.

Judge by level 0 to 100 in tens: 91%, 42%, 33%, 27%, 26%, 25%, 25%, 24%, 24%, 24%, 24%.
Same start, distance from the 100-step result, 5/10/20/50 steps: DDIM 0.34, 0.10, 0.03, 0.01; DDPM 1.36, 1.40, 1.50, 1.34. Two different starts: 1.49.
Squeeze error at 2/4/8/16/32/64 numbers: held-out pictures 0.216, 0.191, 0.160, 0.121, 0.075, 0.036; fine bars 0.563, 0.559, 0.553, 0.539, 0.503, 0.457; tiny ring 0.208, 0.207, 0.196, 0.192, 0.168, 0.132.
Copies within 0.05 of a training dot, perfect score / by chance: 5 dots 95% / 5%; 20 dots 92% / 20%; 100 dots 93% / 74%; 400 dots 100% / 99%. Real network trained on 20 dots only: 55%. Network trained on fresh dots: 23%.
Jump between frames: new noise 1.51, same noise 0.00, turning noise 0.13.
From the Python program only, not matched in JavaScript: average path length to the ring in 50 steps, seed 1, DDIM 0.59 and DDPM 26.0; wave at scale 4, pieces within 0.10 of another outline 30% covered against 73% of the rest (5 seeds; ring and triangle go the same way, the square does not); three-step runs at scales 0, 1, 2, 6, 12 never put more than 31% of dots on the outline (3 seeds).

## Seams (link, do not re-teach)

AI Illustration: using the tools, style, lettering (its session 4), image rights. AI Design: tools and rights at work. Deep Learning: backprop, how networks train. World Models: predicting the next state for planning, and its own meaning of latent state. Computer Vision: reading images.

## Not covered

Derivation of the variational bound, stochastic differential equations, training at scale, fine-tuning on a style or person, ControlNet-style layout control, audio, image law.

## Known limits

Two numbers per picture, four shapes, one label word. The percentages belong to this network. The reasons carry over; the numbers do not. The model is slightly imperfect at scale 1 (for example 94% of wave dots on the outline). Video claims come from papers dated 2022 to 2025: re-check before teaching.
