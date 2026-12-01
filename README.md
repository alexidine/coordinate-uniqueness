# coordinate-uniqueness

Investigating the impact of coordinate / representation scheme on composite methods in computational chemistry

##  introduction

Consider the following (general) scheme:

CCSD(T)/CBS ~ CCSD/CBS + (CCSD(T)/SBS - CCSD/SBS)


This type of delta estimation scheme is very PROPITIOUS (good) if it works.

The excitation in CC, regardless of whether it is explicit or perturbative, is very expensive and scales with the size of the basis set.

## the problem.

in reseasrch, people often apply this sceheme willy-nilly (haphazardly) without much thought or consternation...

BUT

if you live in a capitalist hell-hole (and also in thermodynamics (probably)), there is no such thing as "free lunch"

it turns out that the quantity you choose to estimate from the coordinate scheme is dependent on your representation of the molecular structure.

i will go more in detail in my report :)

## consider HNO (illustration of the problem):

if you have the molecule, HNO, a chemist will typically write it's Z-matrix as the following,

H                               
N 1 RNH*                        
O 2 RNO* 1 AHNO*                
 
where we denote connections (bonds) between N and H, as well as H and O.

HOWEVER,

bonds are fake. As computational chemists, we could just as easily specify a bond ROH rather than RNH or RNO. The resulting optimization scheme should be just as valid.

## new slide

BUT ISN'T TRUE!!!!

## the proof

please wait for my presentation and final report for the results :P

anyways, you will see that there is a deviation in the estimation depending on your coordinate representation.

### why this is a problem

you may think, the error is small, but in certain sub-fields, your measurement needs to be so precise that it will be highly vulnerable to even the smallest fluctuations (e.g., astrochemistry). In these situations, the computational chemist needs to come to the rescue to provide the experimentalist with a proper estimate of what the measured value will be.

## hypothesis

a redundant representation scheme will fix the uniqueness issue.

## an experiment with HNO

test hypothesis with HNO

## findings (results)

no spoilers !!!

## takeaways (conclusions)

shhhh

## what this does not mean

idk yet

## next steps

- try with other molecules
- can we deduce exactly where the ambiguity comes from? can we estimate the numerical precision (variance)?
- write my report before friday

## the end
