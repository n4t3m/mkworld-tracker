"""Reuse image transforms when matching multiple templates against one ROI."""
from collections import OrderedDict

import cv2
import numpy as np


class TemplateCorrelator:
    def __init__(self, templates, *, mask=None):
        self.templates = [np.asarray(template, dtype=np.float32) for template in templates]
        self.mask = mask
        self._cache = OrderedDict()

    @staticmethod
    def _transform(image, shape):
        padded = np.zeros(shape, np.float32)
        padded[:image.shape[0], :image.shape[1]] = image
        return cv2.dft(padded)

    def _kernels(self, shape):
        if shape not in self._cache:
            kernels = [self._transform(template, shape)
                       if template.shape[0] <= shape[0] and template.shape[1] <= shape[1] else None
                       for template in self.templates]
            mask = None if self.mask is None else self._transform(self.mask, shape)
            self._cache[shape] = kernels, mask
            if len(self._cache) > 8:
                self._cache.popitem(last=False)
        self._cache.move_to_end(shape)
        return self._cache[shape]

    def scores(self, image):
        image = np.asarray(image, dtype=np.float32)
        h, w = image.shape
        shape = cv2.getOptimalDFTSize(h), cv2.getOptimalDFTSize(w)
        transformed = self._transform(image, shape)
        kernels, mask = self._kernels(shape)

        def correlation(spectrum, kernel, height, width):
            product = cv2.mulSpectrums(spectrum, kernel, 0, conjB=True)
            values = cv2.idft(product, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
            # Only valid windows are read, so padding to image size suffices;
            # circular wraparound occurs outside this valid region.
            return values[:h - height + 1, :w - width + 1]

        if mask is not None:
            mh, mw = self.mask.shape
            squared = self._transform(image * image, shape)
            energy = np.maximum(correlation(squared, mask, mh, mw), 0)
        else:
            integral = cv2.integral(image, sdepth=cv2.CV_64F)
            squared_integral = cv2.integral(image * image, sdepth=cv2.CV_64F)

            def sums(values, height, width):
                return (values[height:, width:] - values[:-height, width:]
                        - values[height:, :-width] + values[:-height, :-width])

        for template, kernel in zip(self.templates, kernels):
            th, tw = template.shape
            if th > h or tw > w:
                yield np.zeros((1, 1), np.float32)
                continue
            numerator = correlation(transformed, kernel, th, tw)
            if mask is not None:
                denominator = np.sqrt(energy * (template * template).sum())
                yield np.divide(numerator, denominator, out=np.zeros_like(numerator), where=energy >= 4)
            else:
                count = template.size
                total = sums(integral, th, tw)
                template_mean = template.mean(dtype=np.float64)
                template_energy = np.square(template.astype(np.float64) - template_mean).sum()
                if template_energy < 1e-12:
                    yield np.ones_like(numerator)
                    continue
                energy = np.maximum(sums(squared_integral, th, tw) - total * total / count, 0)
                denominator = np.sqrt(energy * template_energy)
                numerator = numerator - total * template_mean
                yield np.clip(np.divide(numerator, denominator, out=np.zeros_like(numerator),
                                        where=denominator > 1e-8), -1, 1).astype(np.float32)
