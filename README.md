<p align="right"><b>English</b> | <a href="README.ko.md">한국어</a></p>

# room-fitting

You usually can't tell if clothes work for you until you try them on in a store, and I'd like to be able to do that at home. This project takes a shop's product photos and size chart, builds a sewing pattern from them, and runs a cloth simulation to put the garment on a virtual body. You can turn it around in 3D. I've also got one shirt walking.

I'm building it alone and writing the code with Claude. You can't shop with it yet. Of the seven garments below, three have passed my own judging: the green tee and both pairs of trousers.

<p align="center">
  <img src="docs/media/walk.gif" width="560" alt="A mannequin in a red printed T-shirt walks, seen from the front and from the side">
</p>
<p align="center"><sub>Cloth simulation moves the shirt. I lifted the print from the product photos.</sub></p>

<p align="center">
  <a href="#where-i-need-help">Where I need help</a> ·
  <a href="#garments">Garments</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#what-works-and-what-doesnt">What works and what doesn't</a> ·
  <a href="#walking">Walking</a> ·
  <a href="#running-it">Running it</a>
</p>

## Where I need help

Mostly I want to know if I'm going the right way. If the goal is checking fit before you buy, would you keep building a pattern and simulating each garment (about 15 minutes apiece), or use a model that predicts the pattern straight from the photos and only simulate at the end?

And if you've worked with cloth: what would you suspect first when measured fabric values still look stiff? The mesh, the pattern, the damping, or just my rendering?

I also have no good way to prove the fit is right, since I've never compared a result with a real person wearing the same shirt. If you know a public dataset that has garment measurements, body measurements and photos of the person wearing it, please point me at it.

If you think the whole approach is a dead end, I'd like to hear that too, preferably with the reason. Please open an issue. Code comments are in English; the work log and most of the notes are in Korean.

## Garments

![Seven garments built in 3D: a printed T-shirt from the front and back, a green tee, a white tee, a burgundy knit, a plain burgundy tee, light blue jeans and wide checked trousers](docs/media/garments.jpg)

Everything in this picture came out of the simulation, and the first two shots are the front and back of one shirt. The trademarks and prints belong to their owners, who have nothing to do with this project.

| Garment | Virtual body | Quality checks | Last AI judging |
|---|---|---|---|
| Green tee, M | 182 cm | pass | 7 and 7, no serious remarks. **Pass** |
| Printed tee, one size (the one walking above) | 176 cm, 78 kg | pass | 6 and 7, 2 serious remarks. **Fail** |
| Plain burgundy tee, M | 160 cm | pass | 7 and 6, 2 serious remarks. **Fail** |
| Burgundy V-neck knit, one size | 176 cm | pass | 6 and 6, 2 serious remarks. **Fail** |
| White tee, L | 182 cm | pass | 5 and 5. **Fail**. Later fixes have not been judged |
| Checked wide trousers, elastic waist | 167 cm | partly checked | 7 and 7, no serious remarks. **Pass** |
| Blue jeans, size 1 | 160 cm | partly checked | 7 and 7, no serious remarks. **Pass** |

<sub>As of 2026-12-27. A garment passes when both judges give it 7 or more and neither has a serious remark. The green tee needed a second try: the same drape got 7 and 6 on December 24, and 7 and 7 that evening after I replaced the way its shadows are drawn. Both judges said the green was too minty. I've corrected that since, so the picture shows a colour they haven't seen.</sub>

The quality checks are plain measurements: whether cloth passes through itself or into the body, how far the garment is from the size chart, and how much the fabric stretches. The five tops have zero intersections, no cloth inside the body, and sizes within 0.3 cm of the chart. Trousers have no cloth passing through itself or the body either, but the size check only understands tops for now.

The judges are AI models, so read the scores with that in mind. Two of them look at six views next to the product photos, without being told anything about the project, and score how real the garment looks. When I gave them real photos of people wearing clothes, they answered 9 and 8.

I also simulated two tees with character prints. Both failed the quality checks because the proportions in their product photos didn't match the size chart, which left me no way to work out how big the print really is.

### Trousers

![The blue jeans from the front and back, and the checked trousers from the front, at an angle and from the back](docs/media/trousers.jpg)

I started dressing bodies in these on December 25. The shoes go on first, then the trousers come down over them, because most of what makes trousers look right happens where the hem lands on the shoe. For the waist I assume a belt or a tailor: the code takes the band in until it fits whoever is wearing it.

Both pairs passed on December 27, and the picture shows the exact versions the judges saw. The jeans had been stuck at 6s. Along the way I gave them a straighter body, leg seams pressed flat the way an iron would, and cloth whose threads grip each other. The last fixes were on the drawing side, mostly the seams and the colour where front and back meet. For the checked pair, the last step up came from a sharper check: I overlay about ten repeats of it from one photo.

Both judges also gave 7 to an earlier checked pair whose body leaned backwards with one knee bent, and neither of them said a word about it. I only noticed because it looked wrong to me. Posture is measured separately now, and the pair above stands straight. What the judges still mention: the back pocket looks drawn on, the cord is flat, and there are hardly any folds between the hip and the calf.

## How it works

![The sewing pattern, the pieces placed around the body, the draped garment, and the garment with its fabric](docs/media/tee-process-en.jpg)

It starts with the photos. The code reads the garment's outline and landmarks, builds a pattern from the size chart, and stands the pieces up around the body. Charts often leave out things like sleeve width, so I measure those on the flat-lay photo. If a measurement is off, the run stops there, before it uses any GPU time.

Next, [ppf-contact-solver](https://github.com/st-tech/ppf-contact-solver) sews the pieces together on a free cloud GPU, drapes them and lets them settle. Trousers take a detour: ppf sews them, [NeDO](https://github.com/zhojyu/nedo) pulls them on over the shoes. An elastic waist then settles in ppf; for the others the last small overlaps are cleared on my PC. I don't paint in any wrinkles.

For the tops, the fabric values are published measurements of similar fabrics, since nobody has measured these particular garments. Trousers aren't there yet. The jeans use the measured bending stiffness plus the grip between threads that makes woven cloth stiffer when it's bent only a little; how strong that grip is I took close to one published denim and then picked by blind comparison with the photo. The checked pair borrows the values of a sweater knit until I find measurements for fleece.

Then the fabric and print from the photos go onto the mesh and the quality checks run. If they pass, an AI that knows nothing about the project sees the old and new versions side by side, in random order, and picks one. I keep the winner. Scoring only happens at the end.

## What works and what doesn't

I can build T-shirts and a V-neck knit from product photos and a size chart, and two pairs of trousers, though I still had to write a few settings for each pair by hand. Front and back prints end up where they should, as long as they fit inside the body panel. I can also swap between sizes M and L on virtual bodies made from a height and weight, and all four combinations I tried pass the quality checks. And I can make a body walk in the shirt.

The main problem is that most of the tops don't look real enough. The judges keep saying they're too smooth and stiff like a tube.

It also breaks on clothes it hasn't seen. On December 16 I tried 20 new tops and not one made it to the end. After fixing the code I reran 10 T-shirts; 5 finished the simulation and 2 of those passed the quality checks. I've only just started on trousers it hasn't seen: it can get from the shop's page to a sewing pattern by itself, and no further yet. One top takes about 15 minutes; trousers take longer. I can't do hoodies, shirts or anything with a zip.

Nor can I show that the fit is right, because I haven't yet compared a result with a real person of the same build wearing the same garment. The bodies are virtual, except in the newest walking clip: that one has a shape I measured from a phone video, and I'm still checking how accurate that is.

My laptop has 16 GB of memory and no NVIDIA GPU, so every simulation has to fit into the free tiers of Kaggle, Modal and Colab.

## Walking

Getting a shirt to walk without looking like rubber took me four days. These are the stages, oldest first.

![Four walking clips side by side, numbered 1 to 4: the first attempt from the front, then three later ones from the side](docs/media/walk-progress.gif)

1. **December 23, thin rubber.** The simulated cloth never lost any energy as it moved, so it kept wobbling. With air drag and the energy cloth loses when it bends, the hem's swing after stopping dropped from 24 mm to 7 mm at most.
2. **A new body, a new walk, a faster solver.** I switched to [NeDO](https://github.com/zhojyu/nedo) and left the air out at first. The hem swung 8.3 cm back and forth.
3. **Wind on the back.** I added air, but it stood still while the body walked into it, like a headwind. The back of the shirt stood 10.1 cm off the body, against 4.9 cm when standing.
4. **Now.** The air close to the body moves along with it. The other fix was in the solver, which had been stopping before each step was fully worked out. Four times as many steps with a quarter of the iterations costs about the same and follows the forces much better. The hem swings 5.4 cm and the back stays at 5.1 cm.

Clip 1 has a different body, walk and solver from the other three, so compare it by eye only.

The current version covers 6.5 seconds and took about 13 minutes on a free T4. The fabric values are a measured cotton jersey's, except the weight: the shop doesn't give one, so I guessed 200 g/m² where the measured jersey was 146.

| Check on the current version | Result |
|---|---|
| Cloth passing through cloth | 1 of 17 frames, in 3 spots |
| Does the hem follow F = ma? | correlation 0.977, median error 0.09 g (0.49 g before the solver fix) |

It isn't finished. The hem still accelerates about 20% less than the forces say it should, I haven't modelled the energy lost in stretching, and this is one shirt on one body doing one walk. I've never had a moving garment judged.

## Changing the size or the body

I put the green tee on two virtual bodies in M and L and measured how much room was left around the chest.

| | 182 cm | 170 cm, 80 kg |
|---|---|---|
| M | 19.1 cm | 11.6 cm |
| L | 25.4 cm | 18.1 cm |

Going from M to L also lowers the hem by 1.1 to 1.5 cm, where the chart says 1.0.

The viewer can colour the garment by its distance from the body. On the plain tee below, the shoulders and chest touch while the sides of the waist stand about 6 cm away.

![Front and back of a tee, coloured by the gap between cloth and body](docs/media/tee-ease-en.jpg)

## What I learned

For a while my garments passed the checks and still looked stiff. Much of that was my own doing: to get past a wrinkle check, I had raised the bending stiffness to about 140 times the measured value. Now a top fails if any fabric value differs from the measured one.

Another time, cloth kept sticking out behind the sleeve. I changed the arm angle, the friction and the height I dressed the body from, and it stayed. When I finally measured the sleeve in the product photo, its cap was about 13 cm high and mine was 6.5. Cutting the pattern to match got rid of it, and the new version won its comparison 6 to 0.

The jeans had a dent and a bulge at the hip that I first blamed on side seams of unequal length. Evening those out changed nothing. The cause was that I'd taken 6 cm off the waist by folding it in at the sides, which dragged the side seams inward. Taking it in at the back instead, where a tailor would, made the dent disappear.

I've also learned not to trust a number just because it gets closer to the photo. I once matched the amount of fine wrinkling, and the result lost 0 to 6 for looking like "crumpled paper". If a change loses the comparison now, I drop it, even when the numbers improve.

## Running it

You can't clone this and run it, because I keep the product photos, model weights and virtual bodies out of the repository. On a machine that has them, run this from the top folder:

```bash
# From photos to a 3D garment in one go (simulation runs on Kaggle)
python drape/make_garment.py products/m<product id>:<size>

# View it in 3D: http://localhost:8765/m<product id>.html
python -m http.server 8765 --bind 127.0.0.1 --directory viewer
```

[drape/HARNESS.md](drape/HARNESS.md) lists the other commands, in Korean. Both pairs of trousers were simulated with `drape/trousers.py`. Two things aren't in this repository yet: the walking code, and the sharper check, which is still an experiment on my machine. With the code here the checked pair comes out the same shape but with a blurrier check.

| Where | What |
|---|---|
| [`drape/`](drape) | Reading photos, patterns, textures, quality checks, viewer and tests |
| [`drape/gpu/`](drape/gpu) | Cloth simulation on free GPUs |
| [`gates.py`](gates.py), [`evidence/`](evidence) | Blocks commits and releases until tests and judging pass, and keeps the records |
| [`STATUS.md`](STATUS.md), [`drape/LOG.md`](drape/LOG.md) | Current state and work log, failures included (Korean) |
| [`charts/`](charts) | Example size charts |
| `fit*.py`, `measure.py` and others at the top, [`blender/`](blender) | Earlier work: measuring body shape from video |

## Built with

| Tool | Used for | License |
|---|---|---|
| [ppf-contact-solver](https://github.com/st-tech/ppf-contact-solver) (ZOZO) | Cloth simulation | Apache-2.0 |
| [NeDO](https://github.com/zhojyu/nedo) | Pulling the trousers on, the walking shirt | Apache-2.0 |
| [GarmentCode](https://github.com/maria-korosteleva/GarmentCode) | Sewing patterns | MIT |
| [Anny](https://github.com/naver/anny) (NAVER) | Virtual bodies | Apache-2.0, body data CC0 |
| [Kimodo](https://github.com/nv-tlabs/kimodo) (NVIDIA) | Walking motion in the first clip (example) | Apache-2.0 |
| [CMU Motion Capture Database](http://mocap.cs.cmu.edu) | Walking motion in the newer clips | See their site |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | Removing photo backgrounds | MIT |
| [DeepFashion2](https://github.com/switchablenorms/DeepFashion2) | Finding garment outlines | Non-commercial research |
| [three.js](https://threejs.org) | 3D viewer | MIT |
| [Blender](https://www.blender.org) | Rendering the walking clip | GPL |
| Claude | Writing code, reading landmarks, comparing and judging | Commercial service |

DeepFashion2 only allows non-commercial research, so the current setup can't be used commercially.
