# `FEXL`
Simple instructions for adding `FEXL` to `Fortran` code in array syntax.

## Simple Setup
The following files need to be customized for `FEXL` to work with your build:
- `make-funroll.py`: The driver for the pre-processor, which tells which files should be parsed and converted. [Needs to be modified]
- `../fexl`: Shortcut for the forward conversion. [Maybe modify]
- `../undo_fexl`: Shortcut for the backward conversion. [Maybe modify]
- `funroller.py`: Actual script that will do the conversion itself. [Maybe modify]

## Simple Examples of `FEXL` Syntax

### Always Add `DEF-FEXL` to Include
You'll need to tell `FEXL` where it is appropriate to add new variable definition lines to the code. If you have a `FEXL` loop inside of a subroutine, you'll need to add

```fortran
SUBROUTINE foobar(arg1,arg2)
USE globals
IMPLICIT NONE
REAL*8, DIMENSION(:,:,:) :: arg1
INTEGER :: arg2
!$DEF-FEXL
...
```

### Trivial Case: Array Syntax
```fortran
!$FEXL {dim=3,var=['arg1','tmp','vari']}
tmp = arg1 * vari**2 / 3.2
vari = tmp * SQRT( arg1 )
!$FEXL
```

### Multi-Line Input Syntax
```fortran
!$FEXL { dim=3,
!$FEXL   var=['arg1','tmp','vari']}
tmp = arg1 * vari**2 / 3.2
vari = tmp * SQRT( arg1 )
!$FEXL
```

### Specify Loop Bounds
```fortran
!$FEXL {dim=3,var=['arg1','tmp','vari'],
!$FEXL  bounds="x1:xn,y1:yn,z1:zn"}
tmp = arg1 * vari**2 / 3.2
vari = tmp * SQRT( arg1 )
!$FEXL
```

### Blended Array Syntax
```fortran
!$FEXL {dim=3,var=['arg1','tmp','vari']}
tmp = arg1 * vari**2 / 3.2
vari = tmp4d[:,:,:,n] * SQRT( arg1 )
!$FEXL
```

### Find and Replace
```fortran
!$FEXL {dim=3,var=['arg1','tmp','vari'],
        replace={'tmp3d':'tmp'} }
tmp = arg1 * vari**2 / 3.2
vari = tmp3d * SQRT( arg1 )
!$FEXL
```
