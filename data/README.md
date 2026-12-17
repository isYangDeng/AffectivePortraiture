# AffectArt data and FFHQ quick test

The AffectArt image pairs and split assignments come from the manifests used for the released checkpoint. The descriptions and image paths are preserved. In this release, the emotion labels were reviewed against the descriptions, with 229 corrections in training and 19 in validation. Descriptions without a clear alternative emotion retain their original label. The released checkpoint predates this annotation review.

| Manifest | Rows | Contents |
| --- | ---: | --- |
| `AffectArt/AffectArt.json` | 1,171 | Training and validation image pairs with reviewed annotations |
| `quick_test/manifest.json` | 16 | Figure 1 input portraits and target emotions, ordered from left to right across each row |

Paths are relative to the containing manifest. In AffectArt, `split` records the original assignment (`train` for 1,053 pairs and `validation` for 118). `img_path` refers to the expressive artwork and `ip_destyle` to its identity-consistent neutral counterpart. Each pair has an emotion label, a description and the original artwork filename. The AffectArt PNGs live in `AffectArt/images/` and are kept outside Git.

The Figure 1 inputs are the original 512 × 512 files from the study's 100-image evaluation subset of [Flickr-Faces-HQ (FFHQ)](https://github.com/NVlabs/ffhq-dataset), identified by comparing them with the reference photographs embedded in the figure. The `panel` field gives the row and column, starting at column 1 on the left. The emotion comes from the figure's column heading.

The saved prompt metadata records apparent age and gender as model estimates. For panel `bottom-4` (`12483.png`), prompt generation uses the study's gender annotation because the AntelopeV2 estimate differs.

## FFHQ photograph credits

The release uses aligned photographs from the Flickr-Faces-HQ dataset by Tero Karras, Samuli Laine and Timo Aila. The study's copies were resized to 512 × 512. The collection and individual photographs have their own terms. Each attribution below follows the official FFHQ metadata. [FFHQ dataset and licence](https://github.com/NVlabs/ffhq-dataset#license) · [FFHQ paper](https://arxiv.org/abs/1812.04948) · [FFHQ metadata](https://github.com/NVlabs/ffhq-dataset#metadata)

- `00442.png` by Todd L. Gilbert. [Original photograph](https://www.flickr.com/photos/agitprop/2666067733/) · [Attribution-NonCommercial License](https://creativecommons.org/licenses/by-nc/2.0/)
- `05280.png` by Colações de Grau UFG. [Original photograph](https://www.flickr.com/photos/colacaoufg/40965083704/) · [Attribution-NonCommercial License](https://creativecommons.org/licenses/by-nc/2.0/)
- `11869.png` by Jeff Moore. [Original photograph](https://www.flickr.com/photos/jeffgmoore/4816657779/) · [Attribution-NonCommercial License](https://creativecommons.org/licenses/by-nc/2.0/)
- `12483.png` by Anthony Knuppel. [Original photograph](https://www.flickr.com/photos/t-o-n-y/2711488019/) · [Attribution License](https://creativecommons.org/licenses/by/2.0/)
- `14715.png` by Masaki Tokutomi. [Original photograph](https://www.flickr.com/photos/tokutomi/9025555556/) · [Attribution-NonCommercial License](https://creativecommons.org/licenses/by-nc/2.0/)
- `16872.png` by Megan Rosenbloom. [Original photograph](https://www.flickr.com/photos/abinka/6874283353/) · [Attribution-NonCommercial License](https://creativecommons.org/licenses/by-nc/2.0/)
- `20684.png` by weinbergcollege. [Original photograph](https://www.flickr.com/photos/weinbergcollege/40190995650/) · [Attribution License](https://creativecommons.org/licenses/by/2.0/)
- `21427.png` by Donald Judge. [Original photograph](https://www.flickr.com/photos/donaldjudge/36861856722/) · [Attribution License](https://creativecommons.org/licenses/by/2.0/)
- `32302.png` by Jonny Hughes. [Original photograph](https://www.flickr.com/photos/jonny2love/41812780860/) · [Attribution-NonCommercial License](https://creativecommons.org/licenses/by-nc/2.0/)
- `32615.png` by Beverly Yuen Thompson. [Original photograph](https://www.flickr.com/photos/snakegirlproductions/36847538783/) · [Attribution-NonCommercial License](https://creativecommons.org/licenses/by-nc/2.0/)
- `36612.png` by Mark Halfmoon. [Original photograph](https://www.flickr.com/photos/markhalfmoon/17287133695/) · [Attribution-NonCommercial License](https://creativecommons.org/licenses/by-nc/2.0/)
- `44569.png` by Camp ASCCA. [Original photograph](https://www.flickr.com/photos/campascca/43534119812/) · [Attribution-NonCommercial License](https://creativecommons.org/licenses/by-nc/2.0/)
- `53019.png` by BTO. [Original photograph](https://www.flickr.com/photos/btouniversity/5025169955/) · [Attribution License](https://creativecommons.org/licenses/by/2.0/)
- `53083.png` by @joefoodie. [Original photograph](https://www.flickr.com/photos/montage_man/5070956391/) · [Attribution License](https://creativecommons.org/licenses/by/2.0/)
- `69108.png` by 3dom. [Original photograph](https://www.flickr.com/photos/visualities/894942870/) · [Attribution-NonCommercial License](https://creativecommons.org/licenses/by-nc/2.0/)
- `69512.png` by Alzheimer's Association Illinois Chapter. [Original photograph](https://www.flickr.com/photos/greaterillinois/41521245292/) · [Attribution License](https://creativecommons.org/licenses/by/2.0/)
