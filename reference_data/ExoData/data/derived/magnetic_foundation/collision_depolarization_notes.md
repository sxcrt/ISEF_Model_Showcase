# Collision / depolarization data provenance and gaps

All numeric entries in `collision_depolarization_parameters_2026-12-23.csv` are quoted from the
acquired TeX sources of Oklopcic & Hirata (2018, ApJL 855, L11, arXiv:1711.05269) and
Oklopcic et al. (2020, ApJ 890, 88, arXiv:1910.02504), which are retained under
`data/raw/Literature/arXiv/`. Values marked derived are explicitly identified and preserve the
equation input in the table.

Key equations preserved:
- q_ij = 2.1e-8 sqrt(13.6 eV / kT) exp(-E_ij / kT) Upsilon_ij / omega_i [cm^3 s^-1]
- Lower-level Hanle regime: B > B_I = 0.2 (fbar_1083 / 1e-4) mG
- Depolarizing threshold at 0.05 au: n_e R > 3 A_ul fbar_1083 = 3e3 s^-1, R ~ 7e-7 cm^3 s^-1 => n_e > 4e9 cm^-3

No numerical values were invented for missing entries. Machine-readable electron-impact
depolarization/elastic/inelastic cross sections, radiative recombination tables and
photoionization cross-section tables were NOT present in the acquired paper TeX, and the
underlying primary collision references (Bray et al. 2000; Sklarew & Dahler 1968; Norcross 1971;
Osterbrock & Ferland; Roberge & Dalgarno 1982; Drake 1971) have not yet been acquired as
machine-readable tables. These are recorded as outstanding acquisition items.
