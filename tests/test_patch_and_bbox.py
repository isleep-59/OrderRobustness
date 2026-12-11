import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from src.data import PatchManager, BBox, parse_ilsvrc_xml, project_bboxes_to_eval_crop, bboxes_to_patch_masks


@pytest.mark.parametrize("image_size,patch_size", [(8, 2), (12, 3), (16, 8)])
def test_split_reconstruct_and_batch_gather(image_size, patch_size):
    manager = PatchManager(image_size=image_size, patch_size=patch_size)
    original = torch.arange(3 * image_size ** 2).reshape(3, image_size, image_size)
    patches = manager.tensor_to_patches(original)
    assert patches.shape == (manager.num_patches, 3, patch_size, patch_size)
    torch.testing.assert_close(manager.reconstruct_from_patches(patches, np.arange(len(patches)))[0], original)
    rng = np.random.default_rng(4)
    perms = np.stack([rng.permutation(len(patches)) for _ in range(7)])
    batch = manager.reconstruct_from_patches(patches, torch.tensor(perms))
    assert batch.shape == (7, 3, image_size, image_size)
    for index, perm in enumerate(perms):
        torch.testing.assert_close(batch[index:index + 1], manager.reconstruct_from_patches(patches, perm))
        torch.testing.assert_close(manager.tensor_to_patches(batch[index]), patches[perm])


def test_mask_does_not_mutate_or_reorder():
    manager = PatchManager(image_size=8, patch_size=2)
    patches = torch.arange(1, 193, dtype=torch.float32).reshape(16, 3, 2, 2)
    saved = patches.clone()
    indices = [1, 7, 15]
    masked = manager.tensor_to_patches(manager.mask_patches(patches, indices)[0])
    assert torch.count_nonzero(masked[indices]) == 0
    keep = np.setdiff1d(np.arange(16), indices)
    torch.testing.assert_close(masked[keep], patches[keep])
    torch.testing.assert_close(patches, saved)
    filled = manager.tensor_to_patches(manager.mask_patches(patches, indices, torch.tensor([1., 2., 3.]))[0])
    torch.testing.assert_close(filled[indices], torch.tensor([1., 2., 3.])[None, :, None, None].expand(3, 3, 2, 2))
    torch.testing.assert_close(manager.mask_patches(patches, [])[0], manager.reconstruct_from_patches(patches, np.arange(16))[0])


def test_pil_preprocessing():
    image = Image.fromarray(np.full((16, 24, 3), 128, dtype=np.uint8))
    manager = PatchManager(image_size=8, patch_size=2)
    assert manager.preprocess_image(image).shape == (3, 8, 8)
    assert manager.image_to_patches(image).shape == (16, 3, 2, 2)
    raw = PatchManager(transform=transforms.Compose([transforms.Resize((8, 8)), transforms.ToTensor()]),
                       image_size=8, patch_size=2)
    torch.testing.assert_close(raw.preprocess_image(image), torch.full((3, 8, 8), 128 / 255))


@pytest.mark.parametrize("size,patch", [(0, 2), (8, 0), (7, 2), (-2, 2)])
def test_patch_geometry_validation(size, patch):
    with pytest.raises(ValueError):
        PatchManager(image_size=size, patch_size=patch)


def test_xml_parsing(tmp_path):
    xml = tmp_path / "boxes.xml"
    xml.write_text('<annotation><size><width>400</width><height>200</height><depth>3</depth></size>'
                   '<object><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>200</xmax><ymax>150</ymax></bndbox></object>'
                   '<object><bndbox><xmin>50.5</xmin><ymin>10</ymin><xmax>300</xmax><ymax>190</ymax></bndbox></object></annotation>')
    size, boxes = parse_ilsvrc_xml(xml)
    assert size == (400, 200)
    assert boxes == [BBox(1, 2, 200, 150), BBox(50.5, 10, 300, 190)]


def test_resize_center_crop_projection():
    boxes = [BBox(100, 50, 300, 150), BBox(0, 0, 400, 200), BBox(0, 0, 1, 1)]
    projected = project_bboxes_to_eval_crop(boxes, (400, 200))
    np.testing.assert_allclose(list(projected[0].__dict__.values()), [0, 48, 224, 176])
    assert projected[1] == BBox(0, 0, 224, 224)
    assert len(projected) == 2


@pytest.mark.parametrize("size", [(19, 13), (13, 19), (17, 11), (11, 17)])
def test_projection_matches_torchvision_integer_rounding(size):
    image = Image.new("RGB", size)
    resized = transforms.Resize(9)(image)  # floor(8 / .875) == 9
    new_w, new_h = resized.size
    left, top = round((new_w - 8) / 2), round((new_h - 8) / 2)
    box = BBox(size[0] * .4, size[1] * .4, size[0] * .6, size[1] * .6)
    projected = project_bboxes_to_eval_crop([box], size, image_size=8)[0]
    np.testing.assert_allclose(list(projected.__dict__.values()),
                               [new_w * .4 - left, new_h * .4 - top, new_w * .6 - left, new_h * .6 - top])


def test_union_overlap_exact_threshold_and_fractional_edges():
    # First two boxes overlap: union is 4/16, sum would be 6/16.
    boxes = [BBox(0, 0, 1.5, 2), BBox(.5, 0, 2, 2), BBox(4, 0, 4.999, 4),
             BBox(-4, 4, 4, 20)]
    masks = bboxes_to_patch_masks(boxes, image_size=8, patch_size=4)
    np.testing.assert_array_equal(masks["foreground"], [0, 2])
    np.testing.assert_array_equal(masks["background"], [1, 3])
    np.testing.assert_allclose(masks["overlap_map"], [.25, .24975, 1, 0])
    assert masks["fg_ratio"] == .5
    assert masks["foreground"].dtype == masks["background"].dtype == np.int64
    assert masks["overlap_map"].dtype == np.float32
    empty = bboxes_to_patch_masks([], image_size=8, patch_size=4)
    assert len(empty["foreground"]) == 0 and empty["fg_ratio"] == 0


def test_union_not_sum_with_duplicate_boxes():
    boxes = [BBox(0, 0, 1, 2)] * 4
    masks = bboxes_to_patch_masks(boxes, image_size=4, patch_size=4)
    assert masks["overlap_map"][0] == .125 and len(masks["foreground"]) == 0
