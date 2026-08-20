import type {
    HTMLAttributes,
    TableHTMLAttributes,
    ThHTMLAttributes,
    TdHTMLAttributes,
  } from 'react'
  
  type TableProps = TableHTMLAttributes<HTMLTableElement>
  
  export function Table({
    className = '',
    children,
    ...props
  }: TableProps) {
    return (
      <div className="overflow-x-auto rounded border border-stroke bg-surface">
        <table
          className={`w-full border-collapse text-sm ${className}`}
          {...props}
        >
          {children}
        </table>
      </div>
    )
  }
  
  export function TableHeader({
    className = '',
    children,
    ...props
  }: HTMLAttributes<HTMLTableSectionElement>) {
    return (
      <thead
        className={`sticky top-0 bg-table-header text-left ${className}`}
        {...props}
      >
        {children}
      </thead>
    )
  }
  
  export function TableBody({
    className = '',
    children,
    ...props
  }: HTMLAttributes<HTMLTableSectionElement>) {
    return (
      <tbody className={className} {...props}>
        {children}
      </tbody>
    )
  }
  
  export function TableRow({
    className = '',
    children,
    ...props
  }: HTMLAttributes<HTMLTableRowElement>) {
    return (
      <tr
        className={`border-b border-stroke last:border-b-0 hover:bg-row-hover ${className}`}
        {...props}
      >
        {children}
      </tr>
    )
  }
  
  export function TableHead({
    className = '',
    children,
    ...props
  }: ThHTMLAttributes<HTMLTableCellElement>) {
    return (
      <th
        className={`px-3 py-2 font-medium text-on-surface ${className}`}
        {...props}
      >
        {children}
      </th>
    )
  }
  
  export function TableCell({
    className = '',
    children,
    ...props
  }: TdHTMLAttributes<HTMLTableCellElement>) {
    return (
      <td
        className={`px-3 py-2 text-on-surface-variant ${className}`}
        {...props}
      >
        {children}
      </td>
    )
  }