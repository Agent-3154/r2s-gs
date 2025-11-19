ns-train splatfacto \
    --pipeline.model.use-scale-regularization=True \
    --pipeline.model.output-depth-during-training=True \
    --pipeline.model.rasterize-mode=antialiased \
    --pipeline.model.camera-optimizer.mode=SO3xR3 \
    --pipeline.model.use-bilateral-grid=True \
    --data data/backpack