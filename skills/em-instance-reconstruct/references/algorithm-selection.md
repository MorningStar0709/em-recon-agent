# Algorithm selection

| Prediction | First candidate | Notes |
|---|---|---|
| Binary separated objects | Connected components | Choose 6/18/26 connectivity explicitly |
| Membrane/boundary probability | Watershed | Derive interior/seed map; tune on validation ROI |
| Affinities | Affinity watershed/agglomeration | Record channel offsets and signs |
| Oversegmented watershed + learned edges | Multicut | Preserve feature/classifier versions |
| Semantic class mask | CC or watershed | Depends on touching-object frequency |
| Center + mask | Seeded watershed | Validate center-to-object association |
