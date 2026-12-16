#!/usr/bin/env python3
"""Golden reference: run the int8 TFLite model with LiteRT's *reference* kernels
(bit-exact integer semantics) and save every intermediate tensor.

Usage: python -I scripts/reference.py MODEL.tflite IMAGE.jpg OUT.npz
"""
import sys
import numpy as np
from PIL import Image
from ai_edge_litert import interpreter as litert


def load_image(path, h, w):
    img = Image.open(path).convert("RGB").resize((w, h), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)[None]


def main():
    model, image, out = sys.argv[1:4]
    it = litert.Interpreter(
        model_path=model,
        experimental_op_resolver_type=litert.OpResolverType.BUILTIN_REF,
        experimental_preserve_all_tensors=True,
    )
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    x = load_image(image, inp["shape"][1], inp["shape"][2])
    it.set_tensor(inp["index"], x)
    it.invoke()

    tensors = {}
    for d in it.get_tensor_details():
        try:
            tensors[f"t{d['index']}"] = it.get_tensor(d["index"])
        except ValueError:
            pass  # tensors without data
    tensors["input_u8"] = x
    np.savez_compressed(out, **tensors)

    probs = it.get_tensor(it.get_output_details()[0]["index"])[0]
    top = np.argsort(probs)[::-1][:5]
    print("golden top-5 (class, uint8 prob):", [(int(i), int(probs[i])) for i in top])


if __name__ == "__main__":
    main()
