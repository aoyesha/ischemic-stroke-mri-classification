import { useState } from 'react'
import { Badge } from '../components/ui/Badge'
import { Card } from '../components/ui/Card'
import { ImageViewer } from '../components/ui/ImageViewer'
import { StatTile } from '../components/ui/StatTile'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '../components/ui/Table'
import { ThresholdSlider } from '../components/ui/ThresholdSlider'
import type { ThresholdMode } from '../components/ui/ThresholdSlider'

export function UiPreview() {
  const [threshold, setThreshold] = useState(0.5)
  const [mode, setMode] = useState<ThresholdMode>('default')

  return (
    <div className="mx-auto max-w-6xl space-y-stack-lg">
      <div>
        <p className="text-sm font-medium text-medical-blue">
          IschemicAI Design System
        </p>
        <h1 className="mt-stack-sm text-3xl font-semibold text-on-surface">
          Shared UI Component Library
        </h1>
        <p className="mt-stack-sm text-on-surface-variant">
          Reusable interface primitives for MRI analysis and model evaluation.
        </p>
      </div>

      <div className="grid gap-stack-md lg:grid-cols-4">
        <Card className="overflow-hidden">
          <div className="bg-navy p-container-padding text-on-primary">
            <p className="text-sm font-medium">Primary</p>
            <p className="mt-stack-sm font-mono text-xs">#111B20</p>
          </div>
          <div className="flex h-12">
            <div className="flex-1 bg-navy" />
            <div className="flex-1 bg-navy-tint" />
            <div className="flex-1 bg-on-surface-variant" />
            <div className="flex-1 bg-outline" />
            <div className="flex-1 bg-outline-variant" />
            <div className="flex-1 bg-table-header" />
          </div>
        </Card>

        <Card className="overflow-hidden">
          <div className="bg-medical-blue p-container-padding text-on-secondary">
            <p className="text-sm font-medium">Accent</p>
            <p className="mt-stack-sm font-mono text-xs">#29292D / #E7E7E9</p>
          </div>
          <div className="flex h-12">
            <div className="flex-1 bg-secondary" />
            <div className="flex-1 bg-medical-blue" />
            <div className="flex-1 bg-secondary-container" />
            <div className="flex-1 bg-outline-variant" />
          </div>
        </Card>

        <Card className="overflow-hidden">
          <div className="bg-teal p-container-padding text-on-surface">
            <p className="text-sm font-medium">Tertiary</p>
            <p className="mt-stack-sm font-mono text-xs">#626268</p>
          </div>
          <div className="flex h-12">
            <div className="flex-1 bg-tertiary-container" />
            <div className="flex-1 bg-on-tertiary-container" />
            <div className="flex-1 bg-teal" />
            <div className="flex-1 bg-table-header" />
          </div>
        </Card>

        <Card className="overflow-hidden">
          <div className="bg-surface p-container-padding">
            <p className="text-sm font-medium text-on-surface">Neutral</p>
            <p className="mt-stack-sm font-mono text-xs text-on-surface-variant">
              #F5F5F7 / #141414
            </p>
          </div>
          <div className="flex h-12">
            <div className="flex-1 bg-on-surface" />
            <div className="flex-1 bg-on-surface-variant" />
            <div className="flex-1 bg-outline" />
            <div className="flex-1 bg-outline-variant" />
            <div className="flex-1 bg-table-header" />
            <div className="flex-1 bg-app-bg" />
          </div>
        </Card>
      </div>

      <div className="grid gap-stack-md lg:grid-cols-3">
        <Card className="p-container-padding">
          <div className="flex items-center justify-between">
            <span className="text-sm text-on-surface-variant">Headline</span>
            <span className="text-xs text-outline">Inter</span>
          </div>
          <div className="mt-stack-md text-6xl font-semibold text-on-surface">
            Aa
          </div>
        </Card>

        <Card className="p-container-padding">
          <div className="flex items-center justify-between">
            <span className="text-sm text-on-surface-variant">Body</span>
            <span className="text-xs text-outline">Inter</span>
          </div>
          <div className="mt-stack-md text-4xl text-on-surface-variant">
            Aa
          </div>
        </Card>

        <Card className="p-container-padding">
          <div className="flex items-center justify-between">
            <span className="text-sm text-on-surface-variant">Label</span>
            <span className="text-xs text-outline">Inter</span>
          </div>
          <div className="mt-stack-md text-3xl font-medium text-on-surface">
            Aa
          </div>
        </Card>
      </div>

      <div className="grid gap-stack-md lg:grid-cols-2">
        <Card className="p-container-padding">
          <p className="mb-stack-md text-sm font-medium text-on-surface">
            Component States
          </p>

          <div className="flex flex-wrap gap-stack-sm">
            <Badge>Absent</Badge>
            <Badge variant="info">Lesion Present</Badge>
            <Badge variant="success">Correct</Badge>
            <Badge variant="error">Incorrect</Badge>
          </div>
        </Card>

        <Card className="p-container-padding">
          <p className="mb-stack-md text-sm font-medium text-on-surface">
            Interface Accents
          </p>

          <div className="space-y-stack-sm">
            <div className="h-2 w-full rounded bg-on-surface" />
            <div className="h-2 w-4/5 rounded bg-medical-blue" />
            <div className="h-2 w-3/5 rounded bg-teal" />
          </div>
        </Card>
      </div>

      <div className="grid gap-stack-md md:grid-cols-3">
        <StatTile value="250" label="MRI cases" />
        <StatTile value="0.94" label="AUC" />
        <StatTile value="91%" label="Accuracy" />
      </div>

      <Card className="overflow-hidden">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Case</TableHead>
              <TableHead>Prediction</TableHead>
              <TableHead>Status</TableHead>
            </TableRow>
          </TableHeader>

          <TableBody>
            <TableRow>
              <TableCell>Case 001</TableCell>
              <TableCell>Lesion Present</TableCell>
              <TableCell>
                <Badge variant="success">Correct</Badge>
              </TableCell>
            </TableRow>

            <TableRow>
              <TableCell>Case 002</TableCell>
              <TableCell>Lesion Absent</TableCell>
              <TableCell>
                <Badge variant="error">Incorrect</Badge>
              </TableCell>
            </TableRow>
          </TableBody>
        </Table>
      </Card>

      <div className="grid gap-stack-md lg:grid-cols-2">
        <Card className="p-container-padding">
          <p className="mb-stack-md text-sm font-medium text-on-surface">
            Prediction Threshold
          </p>

          <ThresholdSlider
            value={threshold}
            onChange={setThreshold}
            mode={mode}
            onModeChange={setMode}
          />
        </Card>

        <ImageViewer
        className="min-h-80"
        toolbar={
            <div className="flex gap-stack-sm text-sm">
            <button type="button">Zoom</button>
            <button type="button">Reset</button>
            </div>
        }
        >
        <div className="text-center">
            <p className="text-lg font-medium text-on-primary">
            MRI / Grad-CAM
            </p>
            <p className="mt-stack-sm text-sm text-on-primary-container">
            Visualization area
            </p>
        </div>
        </ImageViewer>
      </div>
    </div>
  )
}
