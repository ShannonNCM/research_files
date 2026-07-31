      IMPLICIT DOUBLE PRECISION (A-H,O-Z) !all variables starting with A-H or O-Z are double precision the rest are integers
      PARAMETER (natom_mx=10000000) !maximum number of atoms
      PARAMETER (natom_init=4) !number of atoms in the unit cell
      DIMENSION qx(natom_mx),qy(natom_mx),qz(natom_mx) !array to store coordinates
      DIMENSION ntype(natom_mx) !array to store atom types
c
      DIMENSION rnd(natom_mx) !random number for each atom
      !DIMENSION num_P(natom_mx) !unused array (this seems to not be used later in the code, voy a revisar)
      DIMENSION x_init(natom_init) !initial unit cell coordinates
      DIMENSION y_init(natom_init)
      DIMENSION z_init(natom_init)
c
c      integer i, seedsize
      integer seedsize
      integer i ! esto lo agregue yo
      character(len=32) :: arg1, arg2, arg3 ! esto lo agregue yo
      integer total, numB, numSi, tag
      integer,allocatable:: seed(:)

      pi = acos(-1d0)
c
      nfile = 200
c
c--------  Setting (1) :  CELL SIZE  --------
c---- lattice constant of unitcell
      aaa = 3.50580

c---- magnifiation of cell size
c      i = 1
      call get_command_argument(1,arg1)
      read(arg1,*) i !reads the first command-line argument (supercell size multiplier) -> if i=3 then it creates a 3x3x3 supercell
      !reading the ratios
      call get_command_argument(2,arg2)
      read(arg2,*) ratioB
      call get_command_argument(3,arg3)
      read(arg3,*) ratioSi
c--------------------------------------------
!set-up for the supercell, all dimensions use the same multiplier
      ii0 = i
      jj0 = int(1.0*i)
      kk0 = int(1.0*i)
c
      ax = aaa !for the cubic unit cell size (maybe bcc iron with a defined before)
      ay = aaa
      az = aaa
c
      hlx = ax*dble(ii0) !dble converts numerical to double precision 
      hly = ay*dble(jj0)
      hlz = az*dble(kk0)
c
      natom = ii0*jj0*kk0*natom_init !total atoms = number of unt cells * atoms per unit cell

c-----   Setting (2) : ATOMIC RATIO  -----
!% of each elemnt in the supercell
      !ratioB =  0.15d0
      !ratioSi = 0.04d0
c-----------------------------------------------

      nB = int(ratioB*natom) !number of B atoms
      nSi = int(ratioSi*natom) !number of Si atoms
      space = 10d0 !
c
c ---- writes lammps format data file with:
c      atom count, number of atoms types, simulation box boundaries (centered at origin), atomic masses for each type
      write(nfile,*) 'Position data'
      write(nfile,*) ''
      write(nfile,*) natom,'atoms'
      write(nfile,*) 3,'atom types'
      write(nfile,*) ''
c without pbc along x
c      write(nfile,*) -hlx*0.5d0-space, hlx*0.5d0+space, 'xlo xhi'
c with pbc along x
      write(nfile,*) -hlx*0.5d0, hlx*0.5d0, 'xlo xhi'
      write(nfile,*) -hly*0.5d0, hly*0.5d0, 'ylo yhi'
      write(nfile,*) -hlz*0.5d0, hlz*0.5d0, 'zlo zhi'
      write(nfile,*) ''
      write(nfile,*) 'Masses'
      write(nfile,*) ''
      write(nfile,*) 1, 55.845d0
      write(nfile,*) 2, 10.811d0
      write(nfile,*) 3, 28.0855d0
      write(nfile,*) ''
      write(nfile,*) 'Atoms # atomic'
      write(nfile,*) ''
c
c reading the initial data of position
      open(10, file='unitcell.dat', status='old') !reads the coordinates of the atoms in the unit cell from the 'unitcell' file
      do i=1,natom_init
        read(10,*) x_init(i),y_init(i),z_init(i)
      end do
      close(10)

c chosing site numbers where type2 atoms are placed
      call random_seed(size=seedsize) !initiallize random number generator
      allocate(seed(seedsize)) 
c
100   continue
c
      call random_seed(get=seed)
      call random_number(rnd)
c
      total=0
      numB=0
      numSi=0
c
      do ii=1,natom
        r=rnd(ii)
c 
        tag=11
        if(numB .ge. nB) then
          tag = 21
          if(numSi .ge. nSi) then
             tag = 22
             if(total .lt. natom) then
               ntype(ii) = 1
               goto 110
             else
               goto 120
             end if
          end if
        else if(numSi .ge. nSi) then
          tag = 12
        end if
c        
        if(r .gt. ratioB+ratioSi) then
          ntype(ii) = 1
        else if(r .gt. ratioSi) then
          if (tag .ne. 21) then
            ntype(ii) = 2
            numB = numB + 1
          else
            ntype(ii) = 3
            numSi = numSi + 1
          end if
        else
          if(tag .ne. 12) then
            ntype(ii) = 3
            numSi = numSi + 1
          else 
            ntype(ii) = 2
            numB = numB + 1
           end if
        end if
c
110   continue
        total = total +1
c 
      end do
c
120   continue
c
!building the supercell
      n=0
      do ii=1, ii0
         do jj=1, jj0
            do kk=1, kk0
               xx=ax*(dble(ii-1)+0.5d0)-hlx*0.5d0
               yy=ay*(dble(jj-1)+0.5d0)-hly*0.5d0
               zz=az*(dble(kk-1)+0.5d0)-hlz*0.5d0
c
               do ll=1,natom_init
                  n=n+1
                  xx1=xx + x_init(ll)*ax
                  yy1=yy + y_init(ll)*ay
                  zz1=zz + z_init(ll)*az
                  qx(n)=xx1
                  qy(n)=yy1
                  qz(n)=zz1
               enddo
c 
            enddo
         enddo
      enddo
c
c output
c
      do n = 1, natom
        write(nfile,200) n,ntype(n),qx(n),qy(n),qz(n)
 200    format(I9,1X,I1,1X,6E16.8)
      enddo
c
      ratioB2 = real(numB)/real(total)
      ratioSi2 = real(numSi)/real(total)

      write(*,*) "Total number of atoms=",total
      write(*,*) "Number of B atoms=",numB,"(ratio=",ratioB2,")"
      write(*,*) "Number of Si atoms=",numSi,"(ratio=",ratioSi2,")"
c
      END
      
