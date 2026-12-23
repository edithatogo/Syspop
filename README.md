# Synthetic & Simulated Population (SysPop)

![Travel from Silverstream SA2 241800][img-travel]

![Reasons to visit SA2 241800][img-reasons]

![Daily work trips across Auckland][img-work]

*Top: where people travel to from 241800 (Silverstream, Upper Hutt) between
7am and 9am. Middle: reasons why people visit SA2 area 241800. Bottom: where
people go to work in one day (3000 sampled synthetic citizens across Auckland).*

To protect individuals' privacy, most census and survey data are distributed
in aggregated form. Microsimulation models such as agent-based models typically
require individual-level data. **Syspop** modularizes synthesizing individual
populations from aggregated data.

> In New Zealand, individual and unit data are accessible through the
> Integrated Data Infrastructure (IDI), but computational constraints make
> running advanced models inside IDI difficult. Once released in aggregated
> form, **Syspop** regenerates synthetic individual data for linking with other
> data sources.

Outputs from **Syspop** are independent of downstream applications such as
agent-based models. **Syspop** supports both *Python* and *R* (with an emerging
Rust core under `crates/syspop-core`).

The [SysPop GitHub Wiki][wiki] contains setup instructions, input data
descriptions, and broader concepts. For questions, open a
[GitHub issue][issues].

## Contents

* [Installation](#installation)
* [Usage](#usage)
* [Output](#output)

## Installation

It is recommended to install the package via a local conda environment:

```sh
make env
```

Alternatively, for *R*:

```r
renv::restore()
```

## Usage

A synthetic population can be created using Python or R.

### Using Python

```python
from syspop.python.input import new_zealand
from syspop.start import create as syspop_create

output_dir = "/tmp/syspop"
nz_data = new_zealand()
syn_areas = [241300, 241800]

syspop_create(
    syn_areas,
    output_dir,
    population={"structure": nz_data["population_structure"]},
    geography={
        "hierarchy": nz_data["geography_hierarchy"],
        "location": nz_data["geography_location"],
        "address": nz_data["geography_address"],
    },
    household={"composition": nz_data["household_composition"]},
    work={
        "employee": nz_data["work_employee"],
        "employer": nz_data["work_employer"],
    },
    commute={
        "travel_to_work": nz_data["commute_travel_to_work"],
        "travel_to_school": nz_data["commute_travel_to_school"],
    },
    education={
        "school": nz_data["school"],
        "kindergarten": nz_data["kindergarten"],
    },
    shared_space={
        "hospital": nz_data["hospital"],
        "bakery": nz_data["shared_space_bakery"],
        "cafe": nz_data["shared_space_cafe"],
        "department_store": nz_data["shared_space_department_store"],
        "fast_food": nz_data["shared_space_fast_food"],
        "park": nz_data["shared_space_park"],
        "pub": nz_data["shared_space_pub"],
        "restaurant": nz_data["shared_space_restaurant"],
        "supermarket": nz_data["shared_space_supermarket"],
        "wholesale": nz_data["shared_space_wholesale"],
    },
)
```

### Using R

```r
source("syspop/r/global_vars.R")
source("syspop/r/input.R")
source("syspop/start.R")

library(dplyr)
library(tidyr)
library(lubridate)
library(purrr)
library(arrow)
library(uuid)
library(tibble)
library(fs)
library(data.table)

nz_data <- new_zealand()
output_dir <- "/tmp/syspop"
syn_areas <- c(241300, 241800)

create(
  syn_areas = syn_areas,
  output_dir = output_dir,
  population = list(structure = nz_data$population_structure),
  geography = list(
    hierarchy = nz_data$geography_hierarchy,
    location = nz_data$geography_location,
    address = nz_data$geography_address
  ),
  household = list(composition = nz_data$household_composition),
  work = list(
    employee = nz_data$work_employee,
    employer = nz_data$work_employer
  ),
  commute = list(
    travel_to_work = nz_data$commute_travel_to_work,
    travel_to_school = nz_data$commute_travel_to_school
  ),
  education = list(
    school = nz_data$school,
    kindergarten = nz_data$kindergarten
  ),
  shared_space = list(
    hospital = nz_data$hospital,
    bakery = nz_data$shared_space_bakery,
    cafe = nz_data$shared_space_cafe,
    department_store = nz_data$shared_space_department_store,
    fast_food = nz_data$shared_space_fast_food,
    park = nz_data$shared_space_park,
    pub = nz_data$shared_space_pub,
    restaurant = nz_data$shared_space_restaurant,
    supermarket = nz_data$shared_space_supermarket,
    wholesale = nz_data$shared_space_wholesale
  )
)
```

Detailed input descriptions are available in the [Input data wiki][wiki-input].
All arguments in `syspop.create` are optional; see the
[Synthetic population wiki][wiki-synpop] for interdependencies.

Example scripts live in `etc/examples`:

* `run_nz.py` / `run_nz.R`: Creating a New Zealand synthetic population
* `run_diary.py`: Creating agents' diaries
* `run_validation.py`: Creating a validation report
* `run_vis.py`: Creating visualizations

## Output

**Syspop** outputs a table containing attributes for each synthetic individual
(see the [basic attributes wiki][wiki-attrs]):

| area | age | gender | household | school |
| --- | --- | --- | --- | --- |
| 236300 | 0 | female | 236300_4_438 | NaN |
| 236300 | 13 | male | 236300_8_189 | school_23134_primary |
| 236300 | 0 | female | 236300_4_638 | NaN |
| 236300 | 0 | male | 236300_3_220 | NaN |

## R Development

The R version of this package is under development:

* Start a new R env: Run `renv::init()` to initialize renv
* Record R env: Run `renv::snapshot()`
* Reload R env: Run `renv::restore()` to load the renv environment
* Install R packages: Run `renv::install(c("x", "y", "z"))`

## License and Attribution

New work in `edithatogo/Syspop` (including `crates/syspop-core`,
`crates/syspop-python`, `schemas/`, `conductor/`, and CI workflows) is
licensed under the Apache License 2.0. See [LICENSE](LICENSE) and
[NOTICE](NOTICE).

This repository is detached and independently maintained, originally diverging
from the upstream [SysPop repository][upstream] (primary author: `jzanetti`).
Wiki links above reference historical upstream documentation.

[img-travel]: etc/wiki_img/silverstream_travel.gif
[img-reasons]: etc/wiki_img/241800.png
[img-work]: etc/wiki_img/work_place.gif
[upstream]: https://github.com/jzanetti/Syspop
[wiki]: https://github.com/jzanetti/Syspop/wiki
[issues]: https://github.com/edithatogo/Syspop/issues
[wiki-input]: https://github.com/jzanetti/Syspop/wiki/Input-data
[wiki-synpop]: https://github.com/jzanetti/Syspop/wiki/Synthetic-population
[wiki-attrs]: https://github.com/jzanetti/Syspop/wiki/Some-basic-attributes-for-Syspop
