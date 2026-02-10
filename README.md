# README

## Overview

This repository contains **only the modified code** built on top of the
original **AL-QASIDA benchmark**.\
It does **not** include the full benchmark implementation.

Our contribution introduces a **new MBRS evaluation pipeline**, along
with fine-tuned examples for different DA and different
models.

------------------------------------------------------------------------

## Important Note

⚠️ **You must first clone the original AL-QASIDA benchmark repository**
before using this code.

Original AL-QASIDA benchmark repository:\
👉 https://github.com/JHU-CLSP/al-qasida/

This repository is intended to be **merged into the original AL-QASIDA
codebase**, not used as a standalone project.

------------------------------------------------------------------------

## Datasets

All datasets used in this work are **provided as part of the original
AL-QASIDA benchmark** and by **AMIYA Shared Task** https://sites.google.com/view/vardial-2026/shared-tasks.\
No additional datasets are included in this repository.

Please refer to the AL-QASIDA repository for: - Dataset descriptions\
- Data preprocessing\
- Licensing and usage terms

------------------------------------------------------------------------

## How to Use

1.  **Clone the original AL-QASIDA benchmark repository**

    ``` bash
    git clone https://github.com/JHU-CLSP/al-qasida/
    ```

2.  **Add our edited code to the original repository**

    -   Copy or replace the following file:
        -   `eval/evaluator.py`

    This file includes the **new MBRS evaluation pipeline**.

3.  Ensure the directory structure matches the original AL-QASIDA
    repository.

------------------------------------------------------------------------

## Code Structure

-   **`eval/evaluator.py`**
    -   Contains the updated evaluator implementation.
    -   Implements the **MBRS evaluation pipeline**.
-   **`fine-tunning/`**
    -   Includes fine-tuned examples for:
        -   Different DA
        -   Different models
    -   Demonstrates how models are adapted and evaluated using the new
        pipeline.

------------------------------------------------------------------------

## Summary

-   This repository contains **only our code modifications**
-   The **base code and datasets** come from the **AL-QASIDA benchmark**
-   Main contributions:
    -   Integration of a new **MBRS evaluation pipeline**
    -   Fine-tuned examples across multiple dialogue acts and models
