# Third-Party Notices and References

This repository contains original model code and documentation plus a small
set of third-party reference files and derived scientific values. The notices
below are provided for attribution and compliance. They do not grant rights to
the project's own code or documentation (see [LICENSING.md](LICENSING.md)).

---

## 1. HAZEL 2.0 (MIT License)

Two read-only reference files are redistributed verbatim from
[`aasensio/hazel2`](https://github.com/aasensio/hazel2) at commit
`1638c35f2844ae26e95d51c3a18aeab7bc1c65d8`:

- `reference_data/ExoData/data/raw/GitHub/HAZEL2/hazel2-1638c35f2844ae26e95d51c3a18aeab7bc1c65d8/hazel/data/helium.atom`
- `reference_data/ExoData/data/raw/GitHub/HAZEL2/hazel2-1638c35f2844ae26e95d51c3a18aeab7bc1c65d8/src/hazel/io_py.f90`

Both files are unmodified and are used only as read-only benchmark reference
inputs. The upstream license is reproduced below:

```
The MIT License (MIT)

Copyright (c) 2018 Andres Asensio Ramos

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. NIST Atomic Spectra Database (ASD) — NIST Standard Reference Database 78

The atomic model and derived tables use numerical atomic constants and
transition data attributed to:

- A. Kramida, Yu. Ralchenko, J. Reader, and NIST ASD Team (2024).
  *NIST Atomic Spectra Database (version 5.12)*. National Institute of
  Standards and Technology, Gaithersburg, MD.
  DOI: <https://doi.org/10.18434/T4W30F>
  URL: <https://physics.nist.gov/asd>

The raw NIST ASD HTML/CSV downloads previously captured during development
are **not redistributed** in this repository because the NIST Standard
Reference Data terms require prior permission for reproduction, storage, or
transmission of SRD content
(<https://www.nist.gov/srd/public-law>, <https://www.nist.gov/open/license>).
Only the minimum derived factual constants needed by the packaged model and
derived reference tables are retained, with the NIST citation above. No
endorsement by NIST is claimed.

Anyone rebuilding the atomic model from primary NIST data should obtain the
data directly from NIST under the applicable NIST terms.

---

## 3. Literature-derived collision and regime data

The collision/depolarization tables and Hanle/Zeeman regime notes contain
values and formulas cited from:

- Oklopčić, A., & Hirata, C. M. (2018). *A New Window into Escaping
  Exoplanet Atmospheres: The Helium Infrared Signal*. ApJL 855, L11.
  arXiv:1711.05269.
- Oklopčić, A., Silva, M., Montero-Camacho, P., & Hirata, C. M. (2020).
  *Predicting the Observability of the Helium 10830 Å Line in Exoplanet
  Atmospheres*. ApJ 890, 88. arXiv:1910.02504.

These references supply numerical facts and equations; no article text is
redistributed.

---

## 4. Fundamental constants

Constants and unit conversions use CODATA 2022 values published by NIST
(<https://physics.nist.gov/cuu/Constants/>).

---

## 5. Python dependencies

No third-party Python packages are vendored in this repository. Runtime and
test dependencies are installed separately and remain under their own
licenses: NumPy, SciPy, h5py, Matplotlib, and pytest. See
[`requirements.txt`](requirements.txt) and [`pyproject.toml`](pyproject.toml).
