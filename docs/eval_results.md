# VIMA Tiny Eval

Model: `mistral-medium-3-5`
Memory: `demo\episodic_memory.json`

## Summary

| metric | value |
|---|---:|
| questions | 5 |
| raw_avg_term_score | 0.367 |
| memory_avg_term_score | 1.0 |
| retrieval_hit_rate | 1.0 |

## Questions

| id | raw score | memory score | retrieved |
|---|---:|---:|---|
| masonry_near_wall | 0.5 | 1.0 | episode_001, episode_007, episode_002 |
| scaffold_visible | 1.0 | 1.0 | episode_003, episode_008, episode_004 |
| safety_edge_context | 0.0 | 1.0 | episode_002, episode_009, episode_001 |
| material_staging | 0.0 | 1.0 | episode_005, episode_006, episode_002 |
| candidate_not_proof | 0.333 | 1.0 | episode_001, episode_007, episode_003 |

## Notes

Scores are lightweight keyword-coverage sanity checks, not final human labels.
Use this to choose dashboard examples and paper figures before the full run.