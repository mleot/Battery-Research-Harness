---
name: battery-dcr
description: Discover cycling datasets or analyze an uploaded pulse trace and interpret DC resistance with provenance.
---

# Battery pulse resistance

Call `list_datasets` to discover cycling dataset IDs. Inspect the input schema
and applicability metadata for `analyze_dcr`. Select the intended datasets
and specify measurement times in seconds. Poll a returned task handle using
`tasks/get` at its suggested interval until a terminal status arrives.

For a small CSV supplied by the user, use `analyze_uploaded_dcr` if available.
Use the host's file picker. The required columns are test_time_second,
voltage_volt and current_ampere. Identify whether the data are experimental or
simulated. Confirm the charging-positive current convention with the user when
it is unknown. A declined or unsupported convention ends the analysis.

Report the measurement time, resistance in ohms, included pulse count,
diagnostics and input dataset digest. Preserve partial results and exclusions.

To save and replay a catalog request, copy [request.yaml](request.yaml).
Edit its selection and settings, then attach the file as the sole
`request_file` argument to the tool named in the document.
