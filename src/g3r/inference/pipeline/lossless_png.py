"""Select lossless PNG compression for individual exported texture images."""
import os
import weakref

from PIL import Image


def configure(image):
    level = int(os.environ.get('GENRECON_PNG_COMPRESSION', '6'))
    if not 0 <= level <= 9:
        raise ValueError('PNG compression must be an integer from 0 to 9')
    if level == 6:
        return image
    reference = weakref.ref(image)

    def save(fp, format=None, **params):
        # glTF passes an explicit PNG format. Do not change other encoders or
        # monkey-patch Pillow globally. A weak reference avoids image cycles.
        if format is not None and format.upper() == 'PNG':
            params.setdefault('compress_level', level)
        target = reference()
        if target is None:
            raise RuntimeError('Texture image was released before serialization')
        return Image.Image.save(target, fp, format=format, **params)

    image.save = save
    return image
