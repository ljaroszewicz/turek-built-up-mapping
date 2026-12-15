# Built-up Area Mapping around Turek, Poland

A team project for the Remote Sensing course at Warsaw University of Technology.
We developed a rule-based method for mapping built-up areas around Turek using
multispectral Sentinel-2 and PlanetScope imagery.

![Built-up area classification around Turek](Examples/photo.png)

## Method

The workflow aligns imagery to a common 20 m grid. It uses NDVI and MNDWI
to mask vegetation and water, then uses image texture to identify likely
built-up areas. It uses PlanetScope texture where available and falls back
to Sentinel-2 elsewhere.

## Results and limitations

We evaluated the method against BDOT10k using 1,000 pixels sampled inside
mapped built-up areas and 1,000 outside. The method identified about 20%
of the built-up reference pixels in June and 16% in November. It correctly
classified 99–100% of the sampled pixels outside those areas.

The method detected compact development more readily than dispersed
buildings surrounded by vegetation. The reference polygons also include
features such as gardens and courtyards, which helps explain some of the
missed detections.

## My contribution


I helped develop the part of the algorithm that uses the Sobel filter.
Edges between neighboring fields sometimes looked like built-up areas,
so I explored ways to tell them apart.

## Code and sample outputs

- [Python script](map_built_up.py)
- [Built-up classification GeoTIFF](buildings.tif)
- [Classification score](Examples/signal.tif)
- [Water and vegetation mask](Examples/water_and_plants_mask.tif)
- [Full team report (Polish)](Report.pdf)

The published script uses June input data. The November comparison is
documented in the team report. The repository includes sample outputs.
Running the script requires the original Sentinel-2 L2A and PlanetScope scenes.