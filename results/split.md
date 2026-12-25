| Class | Images | Groups | Largest group | Images in groups above 13 | Groups in val | Groups in test | Release: test images that overlap train or val |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| crazing | 300 | 117 | 10 | 0 | 15 | 11 | 23 |
| inclusion | 300 | 67 | 99 | 117 | 13 | 7 | 29 |
| patches | 299 | 159 | 8 | 0 | 17 | 16 | 20 |
| pitted_surface | 299 | 30 | 84 | 232 | 10 | 11 | 28 |
| rolled-in_scale | 300 | 135 | 10 | 0 | 14 | 14 | 23 |
| scratches | 299 | 21 | 99 | 234 | 6 | 9 | 30 |
| total | 1797 | 527 | 99 | 583 | 75 | 67 | 153 |

Two images overlap if their grain correlates with at least 0.6 at some quarter turn and some shift that leaves at least 10% of the image in common, or if they are one of the 24 pairs in `pairs.txt`, which were found by eye. Groups join images that overlap directly or through others, also across classes, and each group is in one split. Groups above 13 images always go to training. A group with images of two classes counts in both rows. The last column is the split of the dataset release, which this project no longer uses.
