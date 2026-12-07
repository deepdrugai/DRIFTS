# DRIFTS Projection Visualization

Interactive 3D visualization demonstrating how two points in 3D space project onto coordinate planes, form projection triangles/planes, and produce a dihedral angle that encodes distance relationships. Built with React + Three.js.

## Prerequisites

- [Node.js](https://nodejs.org/) (v18+)

## Setup

```bash
cd projection-viz
npm install
```

## Running

```bash
npm run dev
```

Opens at [http://localhost:5173](http://localhost:5173).

## Features

- **5-step guided walkthrough**: Points → Projections → Triangles → Extended Planes → Dihedral Angle
- **Draggable points**: Click and drag P or Q in the 3D view to update in real time
- **3 point presets**: Pre-configured examples with different angle characteristics
- **Toggle layers**: Show/hide individual visualization elements
- **5 color palettes**: Switch between Classic, Ocean, Sunset, Forest, and Neon themes
- **Light/dark mode**: Toggle between light and dark backgrounds
- **HD export**: Click the download button to save a high-resolution PNG of the current view

## Build

```bash
npm run build
```

Output goes to `dist/`.
