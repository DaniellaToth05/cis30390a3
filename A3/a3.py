import sys

import numpy as np
import warp as wp
from PIL import Image

device = "cpu"


# mirror indexing back into image if o9utside
@wp.func
def reflect(x: int, n: int):
    if x < 0:
        x = -x
    if x >= n:
        x = 2 * n - 2 - x
    return x

# box blur, average of the kernSize x kernSize neighbourhood
@wp.kernel
def boxBlur(inputImage: wp.array3d(dtype=wp.float32), outputImage: wp.array3d(dtype=wp.float32), kernSize: int):
    i, j, k = wp.tid()
    height = inputImage.shape[0]
    width = inputImage.shape[1]

    # copy alpha
    if k == 3:
        outputImage[i, j, k] = inputImage[i, j, k]
        return

    half = kernSize // 2
    total = float(0.0)

    # add up neighbourhood
    for di in range(-half, half + 1):
        for dj in range(-half, half + 1):
            row = reflect(i + di, height)
            col = reflect(j + dj, width)
            total = total + inputImage[row, col, k]

    outputImage[i, j, k] = total / float(kernSize * kernSize)

# unsharp masking, f + k * (f - blurred)
@wp.kernel
def unsharpMask(inputImage: wp.array3d(dtype=wp.float32), blurredImage: wp.array3d(dtype=wp.float32), outputImage: wp.array3d(dtype=wp.float32), amount: float):
    i, j, k = wp.tid()

    # copy alpha
    if k == 3:
        outputImage[i, j, k] = inputImage[i, j, k]
        return

    original = inputImage[i, j, k]
    edge = original - blurredImage[i, j, k]
    outputImage[i, j, k] = original + amount * edge

# gaussian blur, weights are e^(-(i^2 + j^2) / (2 sigma^2))
@wp.kernel
def gaussianBlur(inputImage: wp.array3d(dtype=wp.float32), outputImage: wp.array3d(dtype=wp.float32), kernSize: int, sigma: float):
    i, j, k = wp.tid()
    height = inputImage.shape[0]
    width = inputImage.shape[1]

    # copy alpha
    if k == 3:
        outputImage[i, j, k] = inputImage[i, j, k]
        return

    half = kernSize // 2
    total = float(0.0)
    weightSum = float(0.0)

    # weighted sum of neighbourhood
    for di in range(-half, half + 1):
        for dj in range(-half, half + 1):
            row = reflect(i + di, height)
            col = reflect(j + dj, width)
            weight = wp.exp(-float(di * di + dj * dj) / (2.0 * sigma * sigma))
            total = total + weight * inputImage[row, col, k]
            weightSum = weightSum + weight

    # divide by sum of weights so brightness stays the same
    outputImage[i, j, k] = total / weightSum

# check arguments
if len(sys.argv) != 6:
    print("wrong command line argument", file=sys.stderr)
    sys.exit(1)

algType = sys.argv[1]
kernSize = int(sys.argv[2])
param = float(sys.argv[3])
inFileName = sys.argv[4]
outFileName = sys.argv[5]

if algType != "-s" and algType != "-n":
    print("error: algType has to be -s or -n", file=sys.stderr)
    sys.exit(1)

if kernSize <= 0 or kernSize % 2 == 0:
    print("error: kernSize has to be positive and odd", file=sys.stderr)
    sys.exit(1)

# load image
image = Image.open(inFileName)
npInData = np.asarray(image, dtype=np.float32)

# greyscale is (h, w) so add a channel axis to make it (h, w, 1)
if npInData.ndim == 2:
    npInData = npInData[:, :, np.newaxis]

inWarpImage = wp.array(npInData, dtype=wp.float32, device=device)
outWarpImage = wp.zeros_like(inWarpImage)

# run kernels
if algType == "-s":
    blurWarpImage = wp.zeros_like(inWarpImage)
    wp.launch(boxBlur, dim=npInData.shape,
              inputs=[inWarpImage, blurWarpImage, kernSize], device=device)
    wp.launch(unsharpMask, dim=npInData.shape,
              inputs=[inWarpImage, blurWarpImage, outWarpImage, param], device=device)
else:
    wp.launch(gaussianBlur, dim=npInData.shape,
              inputs=[inWarpImage, outWarpImage, kernSize, param], device=device)

# get result back from warp
npOutData = outWarpImage.numpy()

# clip to keep values in [0, 255]
npOutData = np.uint8(np.clip(np.rint(npOutData), 0, 255))

# take off the channel axis for greyscale
if image.mode == "L":
    npOutData = npOutData[:, :, 0]

# save image
outImage = Image.fromarray(npOutData)
outImage.save(outFileName)