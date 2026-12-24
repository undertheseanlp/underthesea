import { TextField } from '@mui/material'
import React, { InputHTMLAttributes } from 'react'
import { Control, FieldValues, Path, useController } from 'react-hook-form'

export interface InputFieldProps<T extends FieldValues> extends InputHTMLAttributes<HTMLInputElement> {
  name: Path<T>
  control: Control<T>
  label?: string
}

export function InputField<T extends FieldValues>({
  name,
  control,
  label,
  ...inputProps
}: InputFieldProps<T>) {
  const {
    field: { value, onChange, onBlur, ref },
    fieldState: { invalid, error },
  } = useController({ name, control })
  return (
    <TextField
      fullWidth
      size="small"
      margin="normal"
      label={label}
      onChange={onChange}
      onBlur={onBlur}
      inputRef={ref}
      error={invalid}
      helperText={error?.message}
      variant="outlined"
      inputProps={inputProps}
    />
  )
}
