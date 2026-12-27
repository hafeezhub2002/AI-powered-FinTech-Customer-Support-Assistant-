# Phase 7 End-to-End Evaluation (`hybrid_k5_live`, `gemini-3.5-flash-lite`)

| Metric | Overall (n=32) | Tune (n=21) | Held-out (n=11) |
|---|---:|---:|---:|
| Pass rate | 65.6% | 57.1% | 81.8% |
| Status accuracy | 90.6% | 95.2% | 81.8% |
| Answer correctness (values) | 59.3% | 52.6% | 75.0% |
| Groundedness | 100.0% | 100.0% | 100.0% |
| Citation accuracy | 100.0% | 100.0% | 100.0% |
| Correct-refusal rate | 100.0% | 100.0% | 100.0% |
| False-refusal rate | 11.1% | 5.3% | 25.0% |
| Errors | 0 | 0 | 0 |
| Median latency | 2429.0 ms | 2328 ms | 3046 ms |
| Mean latency | 2817.9 ms | 2672 ms | 3096.4 ms |

## Failures
- **Q01 (tune, factual)**: exp=`answered`, got=`answered`, cit_ok=`True`, missing=['₹50,00,000'], ungrounded=[]
- **Q06 (tune, conditional)**: exp=`answered`, got=`answered`, cit_ok=`True`, missing=['T+5', 'T+1'], ungrounded=[]
- **Q11 (tune, factual)**: exp=`answered`, got=`answered`, cit_ok=`True`, missing=['₹0', '1.0%'], ungrounded=[]
- **Q12 (tune, conditional)**: exp=`answered`, got=`answered`, cit_ok=`True`, missing=['₹999', '18%'], ungrounded=[]
- **Q14 (tune, calculation)**: exp=`answered`, got=`not_found`, cit_ok=`True`, missing=['2.5%', '₹300', '3.49%', '41.88%'], ungrounded=[]
- **Q17 (tune, broken_value)**: exp=`answered`, got=`answered`, cit_ok=`True`, missing=['₹25,000'], ungrounded=[]
- **Q18 (tune, conditional)**: exp=`answered`, got=`answered`, cit_ok=`True`, missing=['6 months'], ungrounded=[]
- **Q19 (held_out, conditional)**: exp=`answered`, got=`not_found`, cit_ok=`True`, missing=['6 months', '1.5%', '24 months', '18%'], ungrounded=[]
- **Q21 (held_out, table_lookup)**: exp=`answered`, got=`not_found`, cit_ok=`True`, missing=['₹25,000', '720', 'PL-PRIME', '₹5,00,001', '₹10,00,000'], ungrounded=[]
- **Q22 (tune, paraphrased)**: exp=`answered`, got=`answered`, cit_ok=`True`, missing=['1.0%'], ungrounded=[]
- **Q26 (tune, follow_up)**: exp=`answered`, got=`answered`, cit_ok=`True`, missing=['8.00%'], ungrounded=[]
