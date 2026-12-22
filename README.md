# What does the Fed say next?

> **Correction, December 2026.** The main result below, that 90% credible intervals cover the truth only 53.6% of the time, came mostly from a flaw in the coverage test. With a fair test on 20 simulated corpora, coverage is about 85%. [Version 2](https://github.com/Alexeypalk/fomc-next-word-prediction-v2) explains the flaw and carries out the next steps listed here. Everything below is version 1 as I presented it in class.

A Bayesian neural language model of Federal Reserve press conferences, and a test of whether its uncertainty can be trusted.

Final project for STCS 6701 (Probabilistic Models and Machine Learning), a PhD-level course, December 2026. The full write-up is in [report/final_report.pdf](report/final_report.pdf).

## The question

An FOMC press conference opens with a prepared statement and then moves into unscripted answers. I model the Chair's next word using the previous two words plus a two-dimensional latent state that drifts over the conference. I then ask two things: does the Bayesian treatment predict better, and do its credible intervals mean what they say?

The data are 63 press conferences. The models train on 2011–2019, with the last 8 of those conferences kept for validation, and are tested on 2020–2022. Scoring uses 267 test occurrences of eight trigger phrases such as "the economy is ___".

## Results

| Model | Log predictive likelihood per slot (nats) | Perplexity (lower is better) |
|---|---|---|
| Unigram | −6.428 | 619.2 |
| Trigram | −6.068 | 431.8 |
| Bigram | −5.305 | 201.3 |
| Neural, MAP | −5.096 | 163.4 |
| Neural, BBVI | −5.073 | 159.6 |

- **The neural model beats the n-grams.** Its perplexity is 21% lower than that of the best one, the bigram.
- **The Bayesian version does not measurably beat the point estimate.** Black-box variational inference (BBVI) leads MAP by 0.024 nats, with a 95% paired-bootstrap interval of [−0.065, +0.113], which includes zero.
- **The credible intervals are far too narrow.** This is the main result. On data simulated from the model itself, nominal 90% intervals contained the truth 53.6% of the time, and nominal 50% intervals 23.8%. I attribute this to the mean-field approximation.
- **One of the two latent dimensions collapsed to the prior.** The surviving one separates prepared statements from question-and-answer speech.

<p>
  <img src="figures/perplexity.png" width="44%" alt="Bar chart of held-out perplexity: unigram 619, trigram 432, bigram 201, MAP 163, BBVI 160">
  <img src="figures/coverage.png" width="44%" alt="Actual against nominal interval coverage in simulation: 50% intervals cover 24%, 90% intervals cover 54%">
</p>

## Method

- **Baselines:** Dirichlet-categorical unigram, bigram and trigram models.
- **Neural model:** two 48-dimensional word embeddings and the latent state feed a 96-unit tanh layer and a softmax over 4,102 words. The latent state has a stationary AR(1) prior.
- **Inference:** MAP, and mean-field BBVI with reparameterization gradients. An encoder infers the latent state from each 100-word block.
- **Checks:** a paired bootstrap, a simulation with known parameters, a posterior-collapse check and a posterior predictive check.

## Limitations

- The encoder reads the whole 100-word block, including the word being predicted and the words after it. For 104 of the 267 test slots, the target word is in the encoder's vocabulary. The neural scores in the table are therefore not strict next-word forecasts. A separate version in section 4 of the notebook has no latent state and sees only the two previous words. It reaches a perplexity of 152.6, though its training setup differs, so the two are not directly comparable.
- The latent state's contribution to prediction was not isolated.
- The coverage result comes from one simulated corpus, and its explanation was reached by elimination, not by comparison with a reference sampler such as HMC.
- The posterior predictive check had too little power to say whether the model fits.
- The relation between trigger phrases and direction words changed between the training and test periods, but every model here assumes it is fixed.

## Next steps

Planned for version 2. None of this is implemented yet, and every result above is from version 1.

1. **Stop the encoder from seeing the answer.** At test time, infer the latent state only from words that come before the one being predicted. Then re-score the neural models, so that their results are true next-word forecasts. This comes first because later comparisons depend on it.
2. **Centre the output bias `c` on the data.** Its prior is centred at zero with a standard deviation of 0.5, but a rare word needs a value near −8, which is 16 standard deviations away. Centring each word's prior on its log frequency in the fit split means `c` only has to learn departures from the base rate.
3. **Use a richer approximation and check it against HMC.** Replace the mean-field family with one that can represent correlation between weights. Then run Hamiltonian Monte Carlo (HMC) on the simulated data, where the model is small enough to sample, as a reference for both approximations. This would test directly whether mean-field causes the narrow intervals.
4. **Repeat the coverage study.** Run it on about 20 simulated corpora, so that the coverage figures have error bars. The latent state is only identified up to a rotation, so the comparison with the truth should use quantities that a rotation does not change.

## Files

| Path | Contents |
|---|---|
| [fomc_next_word.ipynb](fomc_next_word.ipynb) | Code with saved outputs |
| [report/final_report.pdf](report/final_report.pdf) | Final report |
| [report/poster_handout.pdf](report/poster_handout.pdf) | Handout version of the poster. Where a number differs, use the report. |

## Running it

```bash
pip install -r requirements.txt
jupyter notebook fomc_next_word.ipynb
```

The notebook needs `git` and an internet connection, because it downloads the transcripts on first run. A full run takes about 40 minutes by the notebook's own estimate; the saved run took longer. The `RUN_SWEEP`, `RUN_SIM` and `RUN_BBVI` flags in the setup cell skip the slow parts.

The report's analysis of what the latent state and output layer learned is not in the notebook.

## Presentation

<img src="figures/poster_session.jpg" width="360" alt="Alexy standing beside the nine-panel project poster, titled What does the Fed say next?">

Presenting the project poster for STCS 6701 on December 17, 2026.

## Data

Transcripts come from [Trillion Dollar Words](https://github.com/gtfintechlab/fomc-hawkish-dovish) (Shah, Paturi and Chava, ACL 2023), released under CC BY-NC 4.0. They are not included in this repository.
