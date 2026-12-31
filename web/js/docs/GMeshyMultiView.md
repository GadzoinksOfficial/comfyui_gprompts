# Meshy Multi-View (My Key)

Makes a 3D model from 1 to 4 views with **your own Meshy API key**, so it uses the credits of your
Meshy plan and not Comfy credits.

## Setup
1. Make a key at [meshy.ai/settings/api](https://www.meshy.ai/settings/api). API access needs a paid Meshy plan.
2. Paste it in **Settings > Gadzoinks > Meshy API key**. It is never saved in workflows or images.

## Inputs
- **front**: the front view.
- **other_views**: the rest as one batch, from *Load Character Views From Immich*. Works whichever views
  the character has.
- **left**, **back**, **right**: single views, instead of `other_views`. If you connect a view the
  character doesn't have, ComfyUI skips this node.
- **remesh**, **topology**, **target_polycount**: the mesh.
- **texture**, **texture_resolution**, **enable_pbr**, **texture_prompt**, **texture_image**: the texture.
  Use a prompt or an image, not both.
- **pose_mode**: A-pose or T-pose, or empty to keep the pose.
- **ultra_mode**, **ultra_resolution**: finer detail. 4k needs meshy-7.5 or latest.
- **run_number**: change it to pay for another try with the same images and settings.

## Outputs
- `model_file`, `meshy_task_id`, `GLB`, `FBX`: as in ComfyUI's own Meshy node. The files are also saved
  in the output folder.
- `api_usage`: credits used by the last render, and the balance after it. Connect it to *Preview as Text*.

## When something goes wrong
- **Cancelled, connection lost, or ComfyUI restarted**: Meshy keeps working. Run again with the same images
  and settings within 3 days and the node picks up that render, with no new charge.
- **Failed render**: Meshy refunds the credits.
