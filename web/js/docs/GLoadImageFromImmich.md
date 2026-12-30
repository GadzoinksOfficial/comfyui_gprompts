# Load Image From Immich

Steps through the Immich images that pass every filter you set, one per run, and reads the prompt
each was made with.

## Inputs
- **album**, **tag**: names, not case-sensitive. The **▾ choose** buttons list the ones in your Immich.
- **favorites_only**, **min_rating**: `2+` takes 2, 3, 4 and 5 stars. Unrated images count as 0.
- **index**: which image, oldest first. On `increment`, each queued run loads the next one. At 0 the
  list is read again from Immich.
- **max_megapixels**, **aspect**: scale and center-crop the image.
- **asset_id**: load exactly this image. The filters and index are then ignored.
- **server**: which Immich server, from Settings > Gadzoinks.

Set at least one filter, or an asset_id.

## Outputs
The image and its mask, `prompt` and `negative_prompt` (empty if the file has none), the Immich
`description`, `filename`, size, `index`, `count` (how many images match), `asset_id`, and
`metadata` as JSON.
