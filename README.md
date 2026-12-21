# taigong-spatial

Research on **building assemblies**: how walls, floors, roofs and other layered constructions are put together, and how to describe them in a form that software can reason about in space.

> Status: early research. The scope, methods and structure below are a working draft and will change.

---

## Why this research

A building is not a set of isolated objects. It is a set of **assemblies**: layers of material that meet other assemblies at edges, corners, openings and junctions. Most BIM tools model the parts well (a wall type, a floor type, a window family). They model the **relationships between parts** less well: which layer continues through a junction, which one stops, what seals the gap, and in what order things get built.

Those relationships drive cost, buildability, thermal and acoustic performance, fire separation and drawing quality. They are usually worked out by hand in details and specifications, not in the model.

This project asks how much of that knowledge can be made explicit, spatial and computable.

## Research questions

1. **Representation.** What is a minimal, tool-independent way to describe an assembly: its layers, their functions (structure, insulation, membrane, finish), thicknesses, materials and orientation?
2. **Junctions.** How can the meeting of two or more assemblies (wall–floor, wall–wall, wall–roof, wall–opening) be described as a rule rather than drawn case by case?
3. **Continuity.** Can the model check whether functional layers (air barrier, vapour control, thermal envelope, fire line) stay continuous across a building?
4. **Spatial queries.** Given a model, can we answer questions such as "which assemblies bound this room?", "where does this membrane change?" or "which junctions are not yet resolved?"
5. **Sequence.** Can construction order be derived from the assembly and junction descriptions?
6. **Interoperability.** How do these descriptions map to and from existing schemas (IFC, Revit compound structures) without losing meaning?

## Scope

**In scope**

- Layered planar assemblies: walls, floors, roofs, ceilings
- Junctions between those assemblies and at openings
- Layer functions and continuity checks
- Spatial relationships between assemblies, rooms and levels
- Extraction from, and write-back to, authoring tools (Revit first)

**Out of scope for now**

- Structural analysis and sizing
- Detailed MEP systems
- Cost estimating beyond quantities

## Key concepts

| Term | Meaning in this project |
|---|---|
| **Assembly** | An ordered stack of layers that forms one building element type, such as an external wall build-up. |
| **Layer** | One material in an assembly, with a thickness, a material and one or more functions. |
| **Function** | The job a layer does: structure, thermal, air, vapour, water, fire, acoustic, finish. |
| **Junction** | The place where two or more assemblies meet, together with the rule for how their layers are resolved. |
| **Continuity line** | A chain of layers with the same function that should run unbroken around a space or the whole building. |
| **Spatial context** | Which rooms, levels and zones an assembly bounds or separates. |

## Approach

1. **Survey.** Review how assemblies and junctions are represented today in IFC, Revit, other BIM tools and the research literature.
2. **Model.** Define a small data model for assemblies, layers, functions and junctions.
3. **Extract.** Read real project models (starting with Revit) into that data model.
4. **Analyse.** Build spatial queries and continuity checks on top of it.
5. **Test.** Run the checks on sample projects and compare the results against the actual construction details.
6. **Report.** Write up findings, limits and open questions.

## Repository layout (planned)

```
taigong-spatial/
├── docs/          Notes, literature review and findings
├── schema/        Data model for assemblies, layers and junctions
├── src/           Extraction, query and analysis code
│   └── taigong/features/    Construction-timelapse pipeline: common/, generative/ (Track A), structured/ (Track B)
├── samples/       Small example models and assembly definitions
├── notebooks/     Exploratory analysis; 01_pilot.ipynb runs the timelapse pilot in Colab
└── tests/         Local tests (no GPU, no API)
```

## Construction timelapse pipeline

An agent-driven pipeline that turns a text brief into an "empty site → finished building"
timelapse: build stages → hero image → backward edits to the empty site → a clip between each
pair of keyframes → stitched video. Each step is checked, retried and metered (time, tokens,
cost), and every model, host and check can be swapped from one `run.yaml`. It is research
question 5 (Sequence) done generatively first; Track B will derive the stages from the
assembly model instead.

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"   # Python ≥ 3.8, plus ffmpeg
.venv/bin/python -m pytest
.venv/bin/taigong-timelapse run samples/container-home/run.local-fake.yaml --store ./runs-local
```

Details: [src/taigong/features/__docs__/timelapse.md](src/taigong/features/__docs__/timelapse.md).
Generated videos are AI-generated and should be labelled as such when published.

## Related standards and references

- **IFC (ISO 16739)**: `IfcMaterialLayerSet`, `IfcMaterialLayerSetUsage`, `IfcRelConnectsPathElements`, `IfcRelSpaceBoundary`
- **Revit API**: `CompoundStructure`, `CompoundStructureLayer`, `MaterialFunctionAssignment`, wall joins
- **Uniclass / OmniClass**: classification of systems and products

A fuller reading list will live in `docs/`.

## Contributing

This is an open research project. Issues that propose questions, share sample assemblies or point to relevant work are welcome.

## License

To be decided.
